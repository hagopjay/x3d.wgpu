//! The live part of a scene: what X3D's event system changes over time.
//!
//! 🎨 **How X3D animates.** Nothing moves by itself. A `TimeSensor` emits
//! `fraction_changed` (0 → 1 each cycle); a `ROUTE` carries that number
//! into an interpolator's `set_fraction`; the interpolator emits a value
//! (a position, a colour, a rotation…) and another ROUTE carries it into a
//! node's field, such as a Transform's `set_rotation`. One frame of
//! animation is one *cascade* of these events, and X3D's rule is that each
//! ROUTE fires at most once per timestamp, so loops can't run forever.
//!
//! 🦀 **Ownership trick.** [`Scene::advance`] needs to read the event graph
//! *and* write the scene it belongs to. Borrowing both from `self` at once
//! won't compile, so it moves the graph out with `std::mem::take`, works,
//! then puts it back. No `RefCell`, no `unsafe`, no clones.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};

use glam::{Mat4, Quat, Vec2, Vec3};

use crate::scene::{LightKind, Scene};

/// Seconds between the Unix epoch and "now" when the scene loads, as far as
/// TimeSensors are concerned. A huge value makes `startTime='0'` mean "long
/// ago" like in a browser: looping sensors run, one-shot ones have finished.
pub const LOAD_TIME: f64 = 1.0e9;

/// One event's payload.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value {
    Bool(bool),
    Int(i32),
    Float(f32),
    Time(f64),
    Vec2(Vec2),
    Vec3(Vec3),
    /// An SFVec3d: geospatial coordinates, kept in f64 (see [`crate::geo`]).
    Vec3d(glam::DVec3),
    Vec4(glam::Vec4),
    Rotation(Quat),
    /// An SFString, kept in [`Pool::strings`] (see [`Scene::string`]) so `Value` stays `Copy`.
    Str(u32),
    /// An MF value (MFVec3f, MFString, …), kept in [`Pool::lists`] until the next frame.
    List(u32),
}

/// One MF value.
#[derive(Debug, Clone, PartialEq)]
pub enum List {
    Bool(Vec<bool>),
    Int(Vec<i32>),
    Float(Vec<f32>),
    Time(Vec<f64>),
    Vec2(Vec<Vec2>),
    Vec3(Vec<Vec3>),
    Vec4(Vec<glam::Vec4>),
    Rotation(Vec<Quat>),
    Str(Vec<String>),
}

impl List {
    pub fn len(&self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::Int(v) => v.len(),
            Self::Float(v) => v.len(),
            Self::Time(v) => v.len(),
            Self::Vec2(v) => v.len(),
            Self::Vec3(v) => v.len(),
            Self::Vec4(v) => v.len(),
            Self::Rotation(v) => v.len(),
            Self::Str(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// What event values point into: strings (kept) and MF lists (dropped at the start of each frame,
/// [`Scene::advance_with`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Pool {
    pub strings: Vec<String>,
    pub lists: Vec<List>,
}

impl Pool {
    /// `s` as an event value (equal strings share one entry).
    pub fn string(&mut self, s: &str) -> Value {
        crate::envsense::intern(&mut self.strings, s)
    }
    /// `l` as an event value.
    pub fn list(&mut self, l: List) -> Value {
        self.lists.push(l);
        Value::List(self.lists.len() as u32 - 1)
    }
    /// The text of a [`Value::Str`].
    pub fn text(&self, v: Value) -> Option<&str> {
        match v {
            Value::Str(i) => self.strings.get(i as usize).map(String::as_str),
            _ => None,
        }
    }
    /// The MF value of a [`Value::List`].
    pub fn get(&self, v: Value) -> Option<&List> {
        match v {
            Value::List(i) => self.lists.get(i as usize),
            _ => None,
        }
    }
}

/// What a [`ScriptHost`] may look at and change while an event is delivered.
pub struct EventCtx<'a> {
    pub pool: &'a mut Pool,
    pub scene: &'a Scene,
    /// The event graph's nodes (Targets read through [`Scene::read_field`]).
    pub nodes: &'a [AnimNode],
    /// Events the Script sends straight into other nodes' fields (SFNode fields, `directOutput`):
    /// (event-graph node, field in normal form, value). Applied in the same cascade.
    pub direct: Vec<(u32, String, Value)>,
    /// X3D the Script handed to `Browser.createX3DFromString`, in order; the first becomes
    /// [`Scene::created`]`[created_base]`.
    pub created: Vec<String>,
    pub created_base: usize,
    /// Children it added or removed (applied at the end of the cascade, see [`crate::browser`]).
    pub structure: Vec<crate::browser::StructEdit>,
}

impl<'a> EventCtx<'a> {
    /// A context with nothing sent yet; `created_base` is where the next created scene will go in [`Scene::created`].
    pub fn new(pool: &'a mut Pool, scene: &'a Scene, nodes: &'a [AnimNode], created_base: usize) -> Self {
        Self { pool, scene, nodes, direct: Vec::new(), created: Vec::new(), created_base, structure: Vec::new() }
    }
}

impl std::fmt::Debug for EventCtx<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EventCtx").field("direct", &self.direct).finish_non_exhaustive()
    }
}

impl Value {
    /// No NaN or infinity anywhere in it (an MF value is looked up in `pool`).
    pub(crate) fn is_finite(self, pool: &Pool) -> bool {
        match self {
            Self::Bool(_) | Self::Int(_) | Self::Str(_) => true,
            Self::Float(f) => f.is_finite(),
            Self::Time(t) => t.is_finite(),
            Self::Vec2(v) => v.is_finite(),
            Self::Vec3(v) => v.is_finite(),
            Self::Vec3d(v) => v.is_finite(),
            Self::Vec4(v) => v.is_finite(),
            Self::Rotation(q) => q.is_finite(),
            Self::List(_) => match pool.get(self) {
                Some(List::Float(v)) => v.iter().all(|x| x.is_finite()),
                Some(List::Time(v)) => v.iter().all(|x| x.is_finite()),
                Some(List::Vec2(v)) => v.iter().all(|x| x.is_finite()),
                Some(List::Vec3(v)) => v.iter().all(|x| x.is_finite()),
                Some(List::Vec4(v)) => v.iter().all(|x| x.is_finite()),
                Some(List::Rotation(v)) => v.iter().all(|x| x.is_finite()),
                Some(List::Bool(_) | List::Int(_) | List::Str(_)) | None => true,
            },
        }
    }

    pub(crate) fn float(self) -> Option<f32> {
        match self {
            Self::Float(f) => Some(f),
            Self::Time(t) => Some(t as f32),
            Self::Int(i) => Some(i as f32),
            _ => None,
        }
    }
    pub(crate) fn vec3(self) -> Option<Vec3> {
        match self {
            Self::Vec3(v) => Some(v),
            Self::Vec3d(v) => Some(v.as_vec3()),
            Self::Vec2(v) => Some(v.extend(0.0)),
            _ => None,
        }
    }
    /// An SFVec3d, or an SFVec3f widened to one.
    pub(crate) fn vec3d(self) -> Option<glam::DVec3> {
        match self {
            Self::Vec3d(v) => Some(v),
            Self::Vec3(v) => Some(v.as_dvec3()),
            _ => None,
        }
    }
    pub(crate) fn vec2(self) -> Option<Vec2> {
        match self {
            Self::Vec2(v) => Some(v),
            Self::Vec3(v) => Some(v.truncate()),
            _ => None,
        }
    }
    pub(crate) fn rotation(self) -> Option<Quat> {
        match self {
            Self::Rotation(q) => Some(q),
            _ => None,
        }
    }
    pub(crate) fn boolean(self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }
    pub(crate) fn int(self) -> Option<i32> {
        match self {
            Self::Int(i) => Some(i),
            Self::Float(f) => Some(f as i32),
            _ => None,
        }
    }
    pub(crate) fn time(self) -> Option<f64> {
        match self {
            Self::Time(t) => Some(t),
            Self::Float(f) => Some(f64::from(f)),
            _ => None,
        }
    }
}

/// `set_translation`, `translation_changed` and `translation` all name the
/// same field. Routes are matched on this normal form.
pub fn field_name(f: &str) -> &str {
    let f = f.strip_prefix("set_").unwrap_or(f);
    f.strip_suffix("_changed").unwrap_or(f)
}

// ---------------------------------------------------------------------------
// The transform tree
// ---------------------------------------------------------------------------

/// A Transform's fields, kept separately so events can change one of them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trs {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub scale_orientation: Quat,
    pub center: Vec3,
}

impl Default for Trs {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            scale_orientation: Quat::IDENTITY,
            center: Vec3::ZERO,
        }
    }
}

impl Trs {
    /// X3D's Transform: `T · C · R · SR · S · SR⁻¹ · C⁻¹`.
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_translation(self.translation + self.center)
            * Mat4::from_quat(self.rotation)
            * Mat4::from_quat(self.scale_orientation)
            * Mat4::from_scale(self.scale)
            * Mat4::from_quat(self.scale_orientation.inverse())
            * Mat4::from_translation(-self.center)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Local {
    /// Never changes (the scene root, an Inline's placement).
    Fixed(Mat4),
    /// A Transform; events may change its fields.
    Trs(Trs),
    /// A Billboard: turned about `axis` (or, when it is zero, whole) to face the viewer
    /// ([`Scene::set_viewer`]); `rotation` is the turn it has now.
    Billboard { axis: Vec3, rotation: Quat },
    /// A LayoutLayer's or LayoutGroup's Layout: placed for the window by [`Scene::set_viewport`].
    Layout(Mat4),
    /// Text with a ScreenFontStyle: `points` tall on the screen, facing it, in layer `layer`
    /// ([`Scene::set_viewport`], [`Scene::set_viewer`]); `matrix` is where that puts it now.
    Screen { points: f32, layer: u32, matrix: Mat4 },
}

/// One node of the transform tree. Parents always come before children in
/// [`Scene::nodes`], so one forward pass updates every `world`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransformNode {
    pub parent: Option<u32>,
    pub local: Local,
    pub world: Mat4,
}

impl TransformNode {
    pub fn root() -> Self {
        Self { parent: None, local: Local::Fixed(Mat4::IDENTITY), world: Mat4::IDENTITY }
    }
    pub fn local_matrix(&self) -> Mat4 {
        match self.local {
            Local::Fixed(m) => m,
            Local::Trs(t) => t.matrix(),
            Local::Billboard { rotation, .. } => Mat4::from_quat(rotation),
            Local::Layout(m) | Local::Screen { matrix: m, .. } => m,
        }
    }
}

/// A 2D TextureTransform's fields: `Tc' = −C × S × R × C × T × Tc`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextureTransform2D {
    pub center: Vec2,
    pub rotation: f32,
    pub scale: Vec2,
    pub translation: Vec2,
}

impl TextureTransform2D {
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_translation(-self.center.extend(0.0))
            * Mat4::from_scale(self.scale.extend(1.0))
            * Mat4::from_rotation_z(self.rotation)
            * Mat4::from_translation(self.center.extend(0.0))
            * Mat4::from_translation(self.translation.extend(0.0))
    }
}

/// A TextureTransform3D's fields: the same order as 2D, in (s, t, r).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextureTransform3D {
    pub center: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub translation: Vec3,
}

impl TextureTransform3D {
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_translation(-self.center)
            * Mat4::from_scale(self.scale)
            * Mat4::from_quat(self.rotation)
            * Mat4::from_translation(self.center)
            * Mat4::from_translation(self.translation)
    }
}

// ---------------------------------------------------------------------------
// The event graph
// ---------------------------------------------------------------------------

/// Keyed values of an interpolator, one variant per X3D type.
#[derive(Debug, Clone, PartialEq)]
pub enum KeyValues {
    Float(Vec<f32>),
    Vec2(Vec<Vec2>),
    Vec3(Vec<Vec3>),
    /// ColorInterpolator: X3D interpolates colours in HSV space.
    Color(Vec<Vec3>),
    Rotation(Vec<Quat>),
    Int(Vec<i32>),
    Bool(Vec<bool>),
    /// CoordinateInterpolator: `keys × points` values, row by row; sends an MFVec3f (the blended row),
    /// which a [`Target::Coordinate`] takes as its new points.
    Coords(Vec<Vec3>),
    /// NormalInterpolator: `keys × normals`, row by row; sends an MFVec3f of unit vectors (each turned
    /// along the great circle).
    Normals(Vec<Vec3>),
    /// CoordinateInterpolator2D: `keys × points`, row by row; sends an MFVec2f.
    Coords2D(Vec<Vec2>),
}

/// A TimeSensor's pause state and cycle count (see [`Behaviour::TimeSensor`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Timing {
    pub pause: f64,
    pub resume: f64,
    pub paused: bool,
    pub paused_since: f64,
    pub paused_for: f64,
    /// The cycle whose `cycleTime` went out (−1: none since it was activated).
    pub cycle_n: i64,
    /// When it last became active (elapsedTime counts from here, 8.2.4.2).
    pub activated: f64,
    /// How far the cycles have moved from startTime because cycleInterval changed during the run
    /// (19775-1 8.4.1: the place in the cycle is kept).
    pub shift: f64,
    /// The time of the previous frame, so a one-shot run that fell wholly between two frames
    /// still sends its end.
    pub last: f64,
}

impl Timing {
    pub fn new(pause: f64, resume: f64) -> Self {
        Self {
            pause,
            resume,
            paused: false,
            paused_since: 0.0,
            paused_for: 0.0,
            cycle_n: -1,
            activated: 0.0,
            shift: 0.0,
            last: f64::NEG_INFINITY,
        }
    }

    /// Seconds paused since activation, up to `now`.
    pub fn paused_total(&self, now: f64) -> f64 {
        self.paused_for + if self.paused { (now - self.paused_since).max(0.0) } else { 0.0 }
    }
}

/// Nodes that *process* events.
#[derive(Debug, Clone, PartialEq)]
pub enum Behaviour {
    TimeSensor {
        cycle: f64,
        looping: bool,
        start: f64,
        stop: f64,
        enabled: bool,
        active: bool,
        /// The `start` whose one-shot cycle already sent its final fraction
        /// (so a jump past the end — `--time 6` — still lands on the end state).
        finished: f64,
        /// Pause and resume (19775-1 8.2.4, X3DTimeDependentNode): `pauseTime`, `resumeTime`,
        /// whether it is paused now and since when, how long it has been paused since it was
        /// activated (elapsedTime leaves that out), and the cycle `cycleTime` last announced.
        timing: Box<Timing>,
    },
    /// A Viewpoint as an event *source*: binding it sends `bindTime` and
    /// `isBound`, which scenes use to start intro animations.
    /// LoadSensor (9.4.3): what it watches, whether it has an outcome to report at the next cascade, and
    /// whether it is enabled. See [`crate::inline`].
    LoadSensor {
        watch: Vec<crate::inline::Watched>,
        pending: bool,
        enabled: bool,
    },
    /// An Inline's `load` and `url` (9.4.2): `slots` are its places in [`Scene::inlines`] (one per use);
    /// changes asked for wait in `requests` until the cascade is over.
    Inline {
        slots: Vec<u32>,
        load: bool,
        requests: Vec<crate::inline::Request>,
    },
    /// An IMPORTed node (9.2.5): its ROUTEs are copied onto exported node `name` of slot `slot`'s loaded copy.
    Import {
        slot: u32,
        name: String,
    },
    /// A node of Inline content that was unloaded: it takes and sends nothing.
    Unloaded,
    Viewpoint {
        /// Index into `Scene::viewpoints`.
        index: u32,
        /// Bound since the last frame: send the events next frame.
        pending: bool,
    },
    /// Scalar/Position/Position2D/Color/Orientation interpolators, and the
    /// Integer/Boolean sequencers (which step instead of blending).
    Interpolator {
        key: Vec<f32>,
        values: KeyValues,
    },
    /// A RigidBody, a joint or a RigidBodyCollection. A physics host sends what it does with
    /// [`Scene::emit_all`]; events into it wait in `inputs` until the host takes them
    /// ([`Scene::take_physics_inputs`]).
    Physics {
        part: crate::physics::Part,
        inputs: Vec<(&'static str, crate::physics::Input)>,
    },
    /// A CollisionSensor as an event *source* (index into [`Scene::collision_sensors`]): a physics host
    /// sends its `isActive`.
    CollisionSensor {
        index: u32,
    },
    /// SplinePositionInterpolator(2D) / SplineScalarInterpolator: Hermite splines.
    Spline(Box<crate::interp::Spline>),
    /// SquadOrientationInterpolator.
    Squad(Box<crate::interp::Squad>),
    /// A GeoLOD as an event source: `level_changed` when it switches (index into [`Scene::geo_lods`]).
    GeoLod {
        index: u32,
    },
    /// GeoPositionInterpolator: `geovalue_changed` in its geoSystem, `value_changed` in the scene's frame.
    GeoInterpolator(Box<crate::geo::GeoInterpolator>),
    /// NurbsPositionInterpolator (`orientation` false: `value_changed` is the point, 27.4.7) and
    /// NurbsOrientationInterpolator (true: the turn of +Z onto the tangent, 27.4.5), evaluated exactly at
    /// each `set_fraction`. `knot`, `weight`, `order` and `controlPoint` are inputOutput.
    NurbsCurve {
        eval: Box<crate::nurbs::CurveEval>,
        orientation: bool,
    },
    /// NurbsSurfaceInterpolator: an SFVec2f `set_fraction` (u, v) → `position_changed` and `normal_changed`
    /// (27.4.9). `weight` and `controlPoint` are inputOutput.
    NurbsSurface(Box<crate::nurbs::SurfaceEval>),
    /// BooleanSequencer and IntegerSequencer (19775-1 30.2.4, 30.3.1): a step function of the
    /// fraction, plus `next` and `previous`. `at`: the key value last selected, if known.
    Sequencer {
        key: Vec<f32>,
        values: KeyValues,
        at: Option<usize>,
    },
    /// EaseInEaseOut: `set_fraction` → `modifiedFraction_changed`.
    Ease {
        key: Vec<f32>,
        ease: Vec<Vec2>,
    },
    BooleanFilter,
    BooleanToggle {
        state: bool,
    },
    /// MetadataBoolean, MetadataInteger, MetadataFloat, MetadataDouble (as `List::Time`) and MetadataString
    /// (19775-1 7.4): `value` is inputOutput, so an event stores the list and sends it back (4.4.2.2).
    Metadata(Box<List>),
    /// A TouchSensor. Its events come from [`Scene::pointer`] (a picked ray), or from
    /// [`Scene::press`] / [`Scene::release`] (`x3d-view behaviour --click`).
    TouchSensor {
        enabled: bool,
        over: bool,
        active: bool,
        /// DEF names of the grouping nodes around it, nearest first (`""`
        /// for one without a DEF): the sensor senses its parent's geometry.
        groups: Vec<String>,
        /// The transform node whose space `hitPoint` is in (index into [`Scene::nodes`]).
        node: u32,
        /// A GeoTouchSensor: `hitGeoCoord_changed` is sent in this system too.
        geo: Option<crate::geo::GeoSystem>,
    },
    /// A PlaneSensor, CylinderSensor or SphereSensor, run by [`Scene::pointer`].
    Drag(Box<crate::pointer::Drag>),
    /// `set_boolean` (either value) → `triggerTime` = now.
    TimeTrigger,
    /// A chaser or damper (X3D 4 Followers): ticks every frame while active.
    Follower(Box<crate::follow::Follower>),
    /// CoordinateChaser/Damper, TexCoordChaser2D/Damper2D: a whole array follows.
    MfFollower(Box<crate::follow::MfFollower>),
    /// `set_triggerTime` → `triggerTrue` TRUE.
    BooleanTrigger,
    /// A NavigationInfo as an event source: `transitionComplete` when the view rig ends a transition.
    NavigationInfo,
    /// `set_boolean` (either value) → `triggerValue` = `integerKey`.
    IntegerTrigger {
        key: i32,
    },
    /// A ProximitySensor, VisibilitySensor or TransformSensor, run every cascade (see [`crate::envsense`]).
    Env(Box<crate::envsense::EnvSensor>),
    /// A LinePickSensor, PointPickSensor, PrimitivePickSensor or VolumePickSensor, run every cascade (see [`crate::picking`]).
    Pick(Box<crate::picking::PickSensor>),
    /// A KeySensor, run by [`Scene::key`].
    Key(Box<crate::envsense::KeySensor>),
    /// A StringSensor, run by [`Scene::key`].
    Strings(Box<crate::envsense::StringSensor>),
    /// A `Script` whose code is Wasm (project extension). Its events go to a
    /// [`ScriptHost`] during the cascade; `slot` indexes [`Scene::scripts`].
    Script {
        slot: u32,
    },
}

/// Runs the Scripts of a scene (see `script::ScriptRunner` with the `wasm-script`
/// feature). The cascade asks it for events a Script raised since the last
/// frame, and hands it every event routed to a Script, in the same timestamp.
pub trait ScriptHost {
    /// Events Scripts sent outside the cascade (in `prepareEvents`/tick):
    /// (event-graph node, field, value).
    fn take_pending(&mut self) -> Vec<(u32, String, Value)>;
    /// An event arrives at Script node `node`; return the events it sends back.
    fn event(&mut self, node: u32, field: &str, value: Value, now: f64) -> Vec<(String, Value)>;
    /// [`ScriptHost::take_pending`] with the scene's value pool and the scene to read, for hosts whose Scripts
    /// send SFString or MF events ([`Value::Str`], [`Value::List`]) or write other nodes' fields
    /// ([`EventCtx::direct`]). The cascade calls this one; by default it is `take_pending`.
    fn take_pending_with(&mut self, ctx: &mut EventCtx<'_>) -> Vec<(u32, String, Value)> {
        let _ = ctx;
        self.take_pending()
    }
    /// [`ScriptHost::event`] with the value pool and the scene to read (see [`EventCtx`]).
    /// The cascade calls this one; by default it is `event`.
    fn event_with(
        &mut self,
        node: u32,
        field: &str,
        value: Value,
        now: f64,
        ctx: &mut EventCtx<'_>,
    ) -> Vec<(String, Value)> {
        let _ = ctx;
        self.event(node, field, value, now)
    }
    /// Every event of this timestamp has reached Script node `node` (it got at least one): its
    /// `eventsProcessed` runs once, and what it sends joins the same cascade. By default nothing.
    fn events_processed_with(&mut self, node: u32, now: f64, ctx: &mut EventCtx<'_>) -> Vec<(String, Value)> {
        let _ = (node, now, ctx);
        Vec::new()
    }
}

/// A pointer event for a TouchSensor, delivered by the next [`Scene::advance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    /// The button goes down over the sensor's geometry.
    Press(u32),
    /// The button comes up (still over it): `touchTime` fires.
    Release(u32),
}

/// Nodes whose fields events *change*, with the scene parts they own.
/// A DEF'd node USE'd twice owns two of each.
#[derive(Debug, Clone, PartialEq)]
pub enum Target {
    /// `nodes`: indices into [`Scene::nodes`]. `visible`: the pseudo-switches
    /// (indices into [`Scene::switches`]) that X3D 4 `visible` events flip.
    Transform { nodes: Vec<u32>, visible: Vec<u32> },
    /// A Group, Shape (or other bounded node) whose `visible` events can change:
    /// indices into [`Scene::switches`] (0 = shown, −1 = hidden).
    Visible(Vec<u32>),
    /// Indices into [`Scene::materials`].
    Material(Vec<u32>),
    /// Indices into [`Scene::lights`].
    Light(Vec<u32>),
    /// Indices into [`Scene::switches`].
    Switch(Vec<u32>),
    /// Indices into [`Scene::materials`] whose texture matrix this sets.
    TextureTransform { materials: Vec<u32>, fields: TextureTransform2D },
    /// The same for a TextureTransform3D.
    TextureTransform3D { materials: Vec<u32>, fields: TextureTransform3D },
    /// A ComposedShader: its fields by name, as indices into `Scene::shader_fields`.
    Shader(Vec<(String, u32)>),
    /// A MovieTexture: index into [`Scene::movies`] (its time fields; it sends `isActive`, `elapsedTime`, `duration`).
    Movie(u32),
    /// A GeoLocation: `geoCoords` events (in `system`) move its transform nodes ([`Scene::geo`]'s frame).
    GeoLocation { nodes: Vec<u32>, system: crate::geo::GeoSystem, coords: glam::DVec3 },
    /// A Coordinate under an IndexedFaceSet or triangle set: index into [`Scene::morphs`].
    Coordinate(u32),
    /// A Coordinate in a pick sensor's `pickingGeometry`: new `point`s become the pick shape of
    /// `sensors` (event-graph nodes), as points (PointSet) or as `segments` (point index pairs, for a
    /// LineSet or IndexedLineSet). Picking reads them at the start of the next frame (38.2.2).
    PickGeometry { sensors: Vec<u32>, segments: Option<Vec<[u32; 2]>> },
    /// A PickableGroup: its draws (index ranges into [`Scene::draws`], one per use) and its `pickable`.
    Pickable { draws: Vec<(u32, u32)>, on: bool },
    /// A Text whose `string` events re-lay it out into the vertex buffer of [`Scene::morphs`]`[morph]`,
    /// `capacity` triangles long.
    Text { morph: u32, layout: Box<crate::text::TextLayout>, capacity: u32 },
    /// An HAnimDisplacer: displacer `index` of [`Scene::skins`]`[skin]` (its `weight`).
    Displacer { skin: u32, index: u32 },
    /// An HAnimMotion: index into [`Scene::motions`].
    Motion(u32),
    /// An HAnimPose: index into [`Scene::poses`].
    Pose(u32),
    /// An EspduTransform: index into [`Scene::dis`]`.espdus` (it moves its own transform nodes).
    Espdu(u32),
    /// A TransmitterPdu, SignalPdu or ReceiverPdu: index into [`Scene::dis`]`.radios`.
    DisRadio(u32),
    /// A DISEntityManager: index into [`Scene::dis`]`.managers` (a source of `addedEntities`, `removedEntities`).
    DisManager(u32),
    /// A node of the Sound component (Gain, OscillatorSource, SpatialSound…), by DEF: its events update the
    /// field text in [`Scene::sounds`] and queue a [`crate::sound::SoundEvent`] for the host that plays it.
    Sound(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum AnimNode {
    Behaviour(Behaviour),
    Target(Target),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    pub from: u32,
    /// Normal form (see [`field_name`]).
    pub from_field: String,
    pub to: u32,
    pub to_field: String,
}

/// The event graph of a scene.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Animation {
    /// The viewer the scene moves itself, when a host asked for it ([`Scene::drive_viewer`]).
    pub rig: Option<crate::navigate::ViewRig>,
    pub nodes: Vec<AnimNode>,
    /// DEF names, for messages.
    pub names: Vec<String>,
    pub routes: Vec<Route>,
    /// Pointer events waiting for the next cascade.
    pub inputs: Vec<Input>,
    /// Which pointing-device sensors the pointer is over, and which it holds.
    pub pointer: crate::pointer::PointerState,
    /// The strings and MF lists event values point into.
    pub pool: Pool,
    /// Where the viewer is ([`Scene::set_viewer`]), for ProximitySensors and VisibilitySensors.
    pub viewer: Option<crate::envsense::Viewer>,
    /// Keys pressed (`true`) or released since the last cascade ([`Scene::key`]).
    pub keys: Vec<(crate::envsense::Key, bool)>,
    /// Scenes Scripts created and children they added or removed this cascade (see [`crate::browser`]).
    pub created: Vec<String>,
    pub edits: Vec<crate::browser::StructEdit>,
    /// The Viewpoint binding stack (19775-1 7.2.2), as indices into `Scene::viewpoints`, top last.
    /// Empty until the first bind: the first Viewpoint is bound at load.
    pub viewpoint_stack: Vec<u32>,
    /// Binds the user asked for ([`Scene::bind_viewpoint`]), applied in the next cascade.
    pub user_binds: Vec<u32>,
    /// The Viewpoint that events bound in this cascade (the new top of the stack), for [`Changes::viewpoint`].
    pub rebound: Option<u32>,
    /// (node, field) pairs that were sent a NaN or infinity, which was dropped (logged once each).
    pub nonfinite: HashSet<(u32, String)>,
}

impl Animation {
    pub fn is_empty(&self) -> bool {
        self.routes.is_empty()
    }

    /// The event-graph node of Viewpoint `index`, if it has one (only DEFed Viewpoints that events name do).
    fn viewpoint_node(&self, index: u32) -> Option<u32> {
        self.nodes
            .iter()
            .position(|n| matches!(n, AnimNode::Behaviour(Behaviour::Viewpoint { index: i, .. }) if *i == index))
            .map(|i| i as u32)
    }

    /// Viewpoint `index` receives `set_bind` (19775-1 7.2.2): TRUE moves it to the top of the stack
    /// (the old top sends `isBound` FALSE, it sends `isBound` TRUE and `bindTime`); FALSE takes it off,
    /// and if it was on top the one below is bound again.
    pub(crate) fn bind(&mut self, index: u32, on: bool, now: f64, queue: &mut Queue) {
        if self.viewpoint_stack.is_empty() {
            self.viewpoint_stack.push(0);
        }
        let top = self.viewpoint_stack.last().copied();
        let announce = |anim: &Self, vp: u32, bound: bool, queue: &mut Queue| {
            if let Some(n) = anim.viewpoint_node(vp) {
                queue.push_back((n, Cow::Borrowed("isBound"), Value::Bool(bound)));
                if bound {
                    queue.push_back((n, Cow::Borrowed("bindTime"), Value::Time(now)));
                }
            }
        };
        if on {
            if top == Some(index) {
                return;
            }
            self.viewpoint_stack.retain(|&v| v != index);
            self.viewpoint_stack.push(index);
            if let Some(old) = top {
                announce(self, old, false, queue);
            }
            announce(self, index, true, queue);
            self.rebound = Some(index);
        } else if top == Some(index) {
            self.viewpoint_stack.pop();
            announce(self, index, false, queue);
            if let Some(&next) = self.viewpoint_stack.last() {
                announce(self, next, true, queue);
                self.rebound = Some(next);
            }
        } else {
            self.viewpoint_stack.retain(|&v| v != index);
        }
    }

    /// Append another scene's graph, renumbering everything it refers to.
    pub(crate) fn absorb(&mut self, other: &Animation, offsets: &Offsets, inlines: u32) {
        let base = self.nodes.len() as u32;
        let shift = |v: &[u32], by: u32| v.iter().map(|i| i + by).collect::<Vec<_>>();
        for n in &other.nodes {
            self.nodes.push(match n {
                AnimNode::Behaviour(b) => AnimNode::Behaviour(match b {
                    Behaviour::TouchSensor { node, .. } => {
                        let mut b = b.clone();
                        if let Behaviour::TouchSensor { node: n, .. } = &mut b {
                            *n = node + offsets.nodes;
                        }
                        b
                    }
                    Behaviour::Drag(d) => {
                        let mut d = d.clone();
                        d.node += offsets.nodes;
                        Behaviour::Drag(d)
                    }
                    Behaviour::GeoLod { index } => Behaviour::GeoLod { index: index + offsets.geo_lods },
                    Behaviour::Inline { slots, load, requests } => Behaviour::Inline {
                        slots: slots.iter().map(|s| s + inlines).collect(),
                        load: *load,
                        requests: requests.clone(),
                    },
                    Behaviour::Import { slot, name } => Behaviour::Import { slot: slot + inlines, name: name.clone() },
                    Behaviour::LoadSensor { watch, pending, enabled } => Behaviour::LoadSensor {
                        watch: (watch.iter())
                            .map(|w| match *w {
                                crate::inline::Watched::Slot(s) => crate::inline::Watched::Slot(s + inlines),
                                fixed => fixed,
                            })
                            .collect(),
                        pending: *pending,
                        enabled: *enabled,
                    },
                    Behaviour::Pick(p) => {
                        let mut p = p.clone();
                        p.node += offsets.nodes;
                        p.targets.iter_mut().for_each(|t| *t += offsets.draws);
                        Behaviour::Pick(p)
                    }
                    Behaviour::Env(e) => {
                        let mut e = e.clone();
                        e.node += offsets.nodes;
                        if let crate::envsense::EnvKind::Transform { target: Some(t) } = &mut e.kind {
                            *t += offsets.nodes;
                        }
                        Behaviour::Env(e)
                    }
                    _ => b.clone(),
                }),
                AnimNode::Target(t) => AnimNode::Target(match t {
                    Target::Transform { nodes, visible } => Target::Transform {
                        nodes: shift(nodes, offsets.nodes),
                        visible: shift(visible, offsets.switches),
                    },
                    Target::Visible(v) => Target::Visible(shift(v, offsets.switches)),
                    Target::Material(v) => Target::Material(shift(v, offsets.materials)),
                    Target::Light(v) => Target::Light(shift(v, offsets.lights)),
                    Target::Switch(v) => Target::Switch(shift(v, offsets.switches)),
                    Target::TextureTransform { materials, fields } => {
                        Target::TextureTransform { materials: shift(materials, offsets.materials), fields: *fields }
                    }
                    Target::TextureTransform3D { materials, fields } => {
                        Target::TextureTransform3D { materials: shift(materials, offsets.materials), fields: *fields }
                    }
                    Target::Shader(v) => {
                        Target::Shader(v.iter().map(|(n, i)| (n.clone(), i + offsets.shader_fields)).collect())
                    }
                    Target::Coordinate(m) => Target::Coordinate(m + offsets.morphs),
                    Target::Pickable { draws, on } => Target::Pickable {
                        draws: draws.iter().map(|&(a, b)| (a + offsets.draws, b + offsets.draws)).collect(),
                        on: *on,
                    },
                    Target::PickGeometry { sensors, segments } => {
                        Target::PickGeometry { sensors: shift(sensors, base), segments: segments.clone() }
                    }
                    Target::Displacer { skin, index } => {
                        Target::Displacer { skin: skin + offsets.skins, index: *index }
                    }
                    Target::Motion(m) => Target::Motion(m + offsets.motions),
                    Target::Pose(p) => Target::Pose(p + offsets.poses),
                    Target::Movie(m) => Target::Movie(m + offsets.movies),
                    Target::Espdu(i) => Target::Espdu(i + offsets.espdus),
                    Target::DisRadio(i) => Target::DisRadio(i + offsets.radios),
                    Target::DisManager(i) => Target::DisManager(i + offsets.dis_managers),
                    Target::Sound(def) => Target::Sound(def.clone()),
                    Target::GeoLocation { nodes, system, coords } => {
                        Target::GeoLocation { nodes: shift(nodes, offsets.nodes), system: *system, coords: *coords }
                    }
                    Target::Text { morph, layout, capacity } => {
                        Target::Text { morph: morph + offsets.morphs, layout: layout.clone(), capacity: *capacity }
                    }
                }),
            });
        }
        self.names.extend(other.names.iter().cloned());
        self.routes.extend(other.routes.iter().map(|r| Route { from: r.from + base, to: r.to + base, ..r.clone() }));
    }
}

/// How far to shift each index when one scene is spliced into another.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Offsets {
    pub nodes: u32,
    pub materials: u32,
    pub lights: u32,
    pub switches: u32,
    pub shader_fields: u32,
    pub morphs: u32,
    pub skins: u32,
    pub motions: u32,
    pub poses: u32,
    pub draws: u32,
    pub geo_lods: u32,
    pub movies: u32,
    pub espdus: u32,
    pub radios: u32,
    pub dis_managers: u32,
}

// ---------------------------------------------------------------------------
// Interpolation
// ---------------------------------------------------------------------------

/// Which keys bracket `f`, and how far between them (0..1).
pub(crate) fn bracket(key: &[f32], f: f32) -> (usize, usize, f32) {
    let last = key.len().saturating_sub(1);
    if key.is_empty() || f <= key[0] {
        return (0, 0, 0.0);
    }
    if f >= key[last] {
        return (last, last, 0.0);
    }
    // 🦀 `partition_point` = binary search for "first key > f".
    let hi = key.partition_point(|&k| k <= f);
    let lo = hi - 1;
    let span = key[hi] - key[lo];
    (lo, hi, if span > 0.0 { (f - key[lo]) / span } else { 0.0 })
}

/// The step a sequencer is on: the last key ≤ f.
fn step(key: &[f32], f: f32) -> usize {
    key.partition_point(|&k| k <= f).saturating_sub(1)
}

pub(crate) fn rgb_to_hsv(c: Vec3) -> Vec3 {
    let (max, min) = (c.max_element(), c.min_element());
    let d = max - min;
    let h = if d <= 0.0 {
        0.0
    } else if max == c.x {
        ((c.y - c.z) / d).rem_euclid(6.0)
    } else if max == c.y {
        (c.z - c.x) / d + 2.0
    } else {
        (c.x - c.y) / d + 4.0
    } / 6.0;
    let s = if max > 0.0 { d / max } else { 0.0 };
    Vec3::new(h, s, max)
}

pub(crate) fn hsv_to_rgb(hsv: Vec3) -> Vec3 {
    let (h, s, v) = (hsv.x.rem_euclid(1.0) * 6.0, hsv.y, hsv.z);
    let c = v * s;
    let x = c * (1.0 - ((h % 2.0) - 1.0).abs());
    let (r, g, b) = match h as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    Vec3::new(r, g, b) + Vec3::splat(v - c)
}

/// Blend two colours the X3D way: through HSV, the short way round the hue circle.
/// A grey, white or black end has no hue; it takes the other end's, so
/// white → blue fades through pale blues and not through magenta. (What X_ITE
/// does: it fits all 7 colour scenes of the behaviour judge, hue 0 fails 2.)
pub fn lerp_color(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    let (mut ha, mut hb) = (rgb_to_hsv(a), rgb_to_hsv(b));
    let hueless = |c: Vec3| c.y <= 0.0 || c.z <= 0.0;
    if hueless(ha) {
        ha.x = hb.x;
    } else if hueless(hb) {
        hb.x = ha.x;
    }
    if (hb.x - ha.x).abs() > 0.5 {
        ha.x += if hb.x > ha.x { 1.0 } else { -1.0 };
    }
    hsv_to_rgb(ha.lerp(hb, t))
}

fn interpolate(key: &[f32], values: &KeyValues, f: f32) -> Option<Value> {
    let (lo, hi, t) = bracket(key, f);
    Some(match values {
        KeyValues::Float(v) => Value::Float(lerp(*v.get(lo)?, *v.get(hi)?, t)),
        KeyValues::Vec2(v) => Value::Vec2(v.get(lo)?.lerp(*v.get(hi)?, t)),
        KeyValues::Vec3(v) => Value::Vec3(v.get(lo)?.lerp(*v.get(hi)?, t)),
        KeyValues::Color(v) => Value::Vec3(lerp_color(*v.get(lo)?, *v.get(hi)?, t)),
        KeyValues::Rotation(v) => Value::Rotation(v.get(lo)?.slerp(*v.get(hi)?, t)),
        KeyValues::Int(v) => Value::Int(*v.get(step(key, f))?),
        KeyValues::Bool(v) => Value::Bool(*v.get(step(key, f))?),
        // Whole rows: sent as lists by `receive` (they need the pool).
        KeyValues::Coords(_) | KeyValues::Normals(_) | KeyValues::Coords2D(_) => return None,
    })
}

/// `point` reaching a [`Target::PickGeometry`]: its sensors pick with the new points. Whether `to` is one.
fn set_pick_points(anim: &mut Animation, to: u32, field: &str, value: Value) -> bool {
    use crate::picking::PickShape;
    let Some(AnimNode::Target(Target::PickGeometry { sensors, segments })) = anim.nodes.get(to as usize) else {
        return false;
    };
    let (Some(List::Vec3(p)), "point") = (anim.pool.get(value), field) else { return true };
    let shape = match segments {
        Some(s) => PickShape::Segments(
            s.iter().filter_map(|[a, b]| Some((*p.get(*a as usize)?, *p.get(*b as usize)?))).collect(),
        ),
        None => PickShape::Points(p.clone()),
    };
    for s in sensors.clone() {
        if let Some(AnimNode::Behaviour(Behaviour::Pick(ps))) = anim.nodes.get_mut(s as usize) {
            ps.shape = shape.clone();
        }
    }
    true
}

/// [`Scene::initial_value`] for one behaviour; `field` in normal form.
fn behaviour_initial(b: &Behaviour, field: &str, pool: &mut Pool) -> Option<Value> {
    // The first row of a table of `key.len()` rows (19.3.1: an interpolator's value before any
    // input is keyValue[0]); empty without keys.
    fn first_row<T: Clone>(key: &[f32], rows: &[T]) -> Vec<T> {
        if key.is_empty() || rows.len() % key.len() != 0 { Vec::new() } else { rows[..rows.len() / key.len()].to_vec() }
    }
    Some(match (b, field) {
        (Behaviour::Interpolator { key, values }, "value") => match values {
            KeyValues::Float(v) => Value::Float(v.first().copied().unwrap_or(0.0)),
            KeyValues::Vec2(v) => Value::Vec2(v.first().copied().unwrap_or(Vec2::ZERO)),
            KeyValues::Vec3(v) | KeyValues::Color(v) => Value::Vec3(v.first().copied().unwrap_or(Vec3::ZERO)),
            KeyValues::Rotation(v) => Value::Rotation(v.first().copied().unwrap_or(Quat::IDENTITY)),
            KeyValues::Int(v) => Value::Int(v.first().copied().unwrap_or(0)),
            KeyValues::Bool(v) => Value::Bool(v.first().copied().unwrap_or(false)),
            KeyValues::Coords(v) | KeyValues::Normals(v) => pool.list(List::Vec3(first_row(key, v))),
            KeyValues::Coords2D(v) => pool.list(List::Vec2(first_row(key, v))),
        },
        (Behaviour::Interpolator { key, .. } | Behaviour::Sequencer { key, .. }, "key") => {
            pool.list(List::Float(key.clone()))
        }
        (Behaviour::Spline(s), "value") => {
            let v = s.values.first().copied().unwrap_or(glam::Vec4::ZERO);
            match s.dims {
                1 => Value::Float(v.x),
                2 => Value::Vec2(v.truncate().truncate()),
                _ => Value::Vec3(v.truncate()),
            }
        }
        (Behaviour::Spline(s), "key") => pool.list(List::Float(s.source().0.clone())),
        (Behaviour::Spline(s), "keyValue" | "keyVelocity") => {
            let src = s.source();
            let v = if field == "keyValue" { &src.1 } else { &src.2 };
            pool.list(match s.dims {
                1 => List::Float(v.iter().map(|p| p.x).collect()),
                2 => List::Vec2(v.iter().map(|p| p.truncate().truncate()).collect()),
                _ => List::Vec3(v.iter().map(|p| p.truncate()).collect()),
            })
        }
        (Behaviour::Spline(s), "closed") => Value::Bool(s.source().3),
        (Behaviour::Spline(s), "normalizeVelocity") => Value::Bool(s.source().4),
        (Behaviour::TimeSensor { active, .. }, "isActive") => Value::Bool(*active),
        (Behaviour::TimeSensor { timing, .. }, "isPaused") => Value::Bool(timing.paused),
        (Behaviour::TimeSensor { enabled, .. }, "enabled") => Value::Bool(*enabled),
        (Behaviour::TimeSensor { looping, .. }, "loop") => Value::Bool(*looping),
        (Behaviour::TimeSensor { cycle, .. }, "cycleInterval") => Value::Time(*cycle),
        (Behaviour::TimeSensor { start, .. }, "startTime") => Value::Time(*start),
        (Behaviour::TimeSensor { stop, .. }, "stopTime") => Value::Time(*stop),
        (Behaviour::TimeSensor { timing, .. }, "pauseTime") => Value::Time(timing.pause),
        (Behaviour::TimeSensor { timing, .. }, "resumeTime") => Value::Time(timing.resume),
        (Behaviour::BooleanToggle { state }, "toggle") => Value::Bool(*state),
        (Behaviour::Inline { load, .. }, "load") => Value::Bool(*load),
        (Behaviour::NurbsCurve { eval, .. }, "knot") => pool.list(List::Time(eval.knot.clone())),
        (Behaviour::NurbsCurve { eval, .. }, "weight") => pool.list(List::Time(eval.weight.clone())),
        (Behaviour::NurbsCurve { eval, .. }, "order") => Value::Int(eval.order),
        (Behaviour::NurbsSurface(s), "weight") => pool.list(List::Time(s.weight.clone())),
        (Behaviour::Metadata(l), "value") => pool.list((**l).clone()),
        (Behaviour::IntegerTrigger { key }, "integerKey") => Value::Int(*key),
        (Behaviour::Follower(f), "isActive") => Value::Bool(f.active),
        (Behaviour::Env(e), "isActive") => Value::Bool(e.active),
        (Behaviour::Env(e), "enabled") => Value::Bool(e.enabled),
        (Behaviour::Env(e), "center") => Value::Vec3(e.center),
        (Behaviour::Env(e), "size") => Value::Vec3(e.size),
        (Behaviour::Pick(p), "isActive") => Value::Bool(p.active),
        (Behaviour::NavigationInfo, "transitionComplete") => Value::Bool(false),
        _ => return None,
    })
}

/// The row of `rows` (`key.len()` rows of equal length) at fraction `f`, blended by `mix`.
fn rows_at<T: Copy>(key: &[f32], rows: &[T], f: f32, mix: impl Fn(T, T, f32) -> T) -> Option<Vec<T>> {
    if key.is_empty() || rows.len() % key.len() != 0 {
        return None;
    }
    let n = rows.len() / key.len();
    let (lo, hi, t) = bracket(key, f);
    let (a, b) = (&rows[lo * n..(lo + 1) * n], &rows[hi * n..(hi + 1) * n]);
    Some(a.iter().zip(b).map(|(&p, &q)| mix(p, q, t)).collect())
}

/// Turn unit vector `a` toward `b` along the great circle (X3D's NormalInterpolator).
fn slerp_normal(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    let (a, b) = (a.normalize_or_zero(), b.normalize_or_zero());
    let cos = a.dot(b).clamp(-1.0, 1.0);
    let angle = cos.acos();
    if angle < 1e-5 || (std::f32::consts::PI - angle) < 1e-5 {
        return a.lerp(b, t).normalize_or(a);
    }
    let s = angle.sin();
    (a * ((1.0 - t) * angle).sin() / s + b * (t * angle).sin() / s).normalize_or(a)
}

/// An MF value's items as follower values (empty if it is not an array of `kind`).
fn fvs_of(l: Option<&List>, kind: crate::follow::Kind) -> Vec<crate::follow::Fv> {
    use crate::follow::{Fv, Kind};
    match (l, kind) {
        (Some(List::Vec3(v)), Kind::Vec3) => v.iter().map(|p| Fv::Lin(p.extend(0.0))).collect(),
        (Some(List::Vec2(v)), Kind::Vec2) => v.iter().map(|p| Fv::Lin(p.extend(0.0).extend(0.0))).collect(),
        _ => Vec::new(),
    }
}

/// What an MF follower sends: its array (`value_changed`) and `isActive`.
fn mf_follower_events(
    node: u32,
    kind: crate::follow::Kind,
    (value, active, echo): crate::follow::MfOut,
    pool: &mut Pool,
    queue: &mut Queue,
) {
    use crate::follow::{Fv, Kind};
    if let Some((field, v)) = echo {
        queue.push_back((node, Cow::Borrowed(field), v));
    }
    if let Some(items) = value {
        let lin = |f: &Fv| match f {
            Fv::Lin(v) => *v,
            _ => glam::Vec4::ZERO,
        };
        let list = match kind {
            Kind::Vec2 => List::Vec2(items.iter().map(|f| lin(f).truncate().truncate()).collect()),
            _ => List::Vec3(items.iter().map(|f| lin(f).truncate()).collect()),
        };
        queue.push_back((node, Cow::Borrowed("value"), pool.list(list)));
    }
    if let Some(a) = active {
        queue.push_back((node, Cow::Borrowed("isActive"), Value::Bool(a)));
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

// ---------------------------------------------------------------------------
// One frame
// ---------------------------------------------------------------------------

/// What one call to [`Scene::advance`] changed, so a renderer can update
/// only what it must.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Changes {
    pub transforms: bool,
    pub materials: bool,
    pub lights: bool,
    pub switches: bool,
    pub shader_fields: bool,
    /// A Coordinate took new points ([`Scene::morphs`]): their meshes need new vertices.
    pub morphs: bool,
    /// Draws were added (a Script's `addChildren`): upload the scene again.
    pub scene: bool,
    /// Events delivered this frame.
    pub events: usize,
    /// Events bound this Viewpoint (an index into `Scene::viewpoints`): the viewer should switch to it.
    pub viewpoint: Option<usize>,
}

impl Changes {
    pub fn any(&self) -> bool {
        self.transforms
            || self.materials
            || self.lights
            || self.switches
            || self.shader_fields
            || self.morphs
            || self.scene
    }

    /// Fold another frame's changes into these.
    pub fn merge(&mut self, o: Changes) {
        self.transforms |= o.transforms;
        self.materials |= o.materials;
        self.lights |= o.lights;
        self.switches |= o.switches;
        self.shader_fields |= o.shader_fields;
        self.morphs |= o.morphs;
        self.scene |= o.scene;
        self.events += o.events;
        if o.viewpoint.is_some() {
            self.viewpoint = o.viewpoint;
        }
    }
}

impl Scene {
    /// Run the event graph at `t` seconds after loading and apply what it
    /// changes. Deterministic: the same `t` always gives the same state for
    /// time-driven animation, so `render --time 2.5` is reproducible.
    pub fn advance(&mut self, t: f64) -> Changes {
        self.advance_with(t, None)
    }

    /// [`Scene::advance`] to `t` from wherever the scene is, for a still at `t`: one step, or, when
    /// the scene has Followers (which integrate frame by frame) or environmental sensors (which see
    /// the scene as the last frame left it), 60 steps a second from load.
    pub fn advance_to(&mut self, t: f64) -> Changes {
        self.advance_to_with(t, None)
    }

    /// [`Scene::advance_to`] with a host for the scene's Scripts.
    pub fn advance_to_with(&mut self, t: f64, mut host: Option<&mut dyn ScriptHost>) -> Changes {
        let steps = self.animation.nodes.iter().any(|n| {
            matches!(
                n,
                AnimNode::Behaviour(
                    Behaviour::Follower(_) | Behaviour::MfFollower(_) | Behaviour::Env(_) | Behaviour::Pick(_)
                )
            )
        });
        if !steps {
            return self.advance_inner(t, host, true);
        }
        let mut changes = Changes::default();
        let frames = (t.max(0.0) * 60.0).ceil() as u64;
        for k in 1..=frames {
            let h: Option<&mut dyn ScriptHost> = match &mut host {
                Some(h) => Some(&mut **h),
                None => None,
            };
            changes.merge(self.advance_inner((k as f64 / 60.0).min(t), h, true));
        }
        changes
    }

    /// [`Scene::advance`] with a host for the scene's Scripts. Without one,
    /// events routed to a Script are dropped.
    pub fn advance_with(&mut self, t: f64, host: Option<&mut dyn ScriptHost>) -> Changes {
        self.advance_inner(t, host, false)
    }

    /// [`Scene::advance_with`]; `wait`: a still, whose streamed GeoLOD tiles are loaded before it goes on.
    fn advance_inner(&mut self, t: f64, host: Option<&mut dyn ScriptHost>, wait: bool) -> Changes {
        let (mut geo, mut levels) =
            if self.geo_lods.is_empty() { Default::default() } else { self.step_geo_lods(wait) };
        if !self.movies.is_empty() {
            let (moved, sent) = self.step_movies(LOAD_TIME + t.max(0.0));
            geo.materials |= moved;
            levels.extend(sent);
        }
        let mut levels: Vec<(u32, Cow<'static, str>, Value)> =
            levels.into_iter().map(|(n, f, v)| (n, Cow::Borrowed(f), v)).collect();
        let dis = if self.dis.is_empty() { None } else { Some(self.step_dis(LOAD_TIME + t.max(0.0))) };
        let mut anim = std::mem::take(&mut self.animation);
        // A new frame: last frame's MF values are gone.
        anim.pool.lists.clear();
        if let Some((moved, events)) = dis {
            geo.merge(moved);
            levels.extend(
                events.into_iter().map(|(n, f, v)| (n, Cow::Borrowed(f), crate::dis::to_value(v, &mut anim.pool))),
            );
        }
        // HAnimMotions show their frame for this moment first; events may then move the joints further.
        // HAnimMotions step in the cascade (their frameIndex and elapsedTime are events of this timestamp).
        let mut moved = false;
        if !self.poses.is_empty() {
            let (posed, active) = self.step_poses(LOAD_TIME + t.max(0.0));
            moved |= posed;
            for (i, on) in active {
                let source =
                    anim.nodes.iter().position(|n| matches!(n, AnimNode::Target(Target::Pose(p)) if *p as usize == i));
                if let Some(s) = source {
                    levels.push((s as u32, Cow::Borrowed("isActive"), Value::Bool(on)));
                }
            }
        }
        let mut changes = self.cascade(&mut anim, LOAD_TIME + t.max(0.0), Vec::new(), levels, None, host);
        changes.merge(geo);
        self.animation = anim;
        if moved {
            self.update_worlds();
            self.update_light_worlds();
            changes.transforms = true;
            changes.morphs |= self.pose_skins();
        }
        changes
    }

    /// Send events out of the event-graph node `from` (a source such as a RigidBody) along its
    /// ROUTEs at `t`, run the cascade, and apply what it changes.
    pub fn emit(&mut self, from: u32, fields: &[(&str, Value)], t: f64) -> Changes {
        let mut anim = std::mem::take(&mut self.animation);
        let mut to = Vec::new();
        for r in anim.routes.iter().filter(|r| r.from == from) {
            for (f, v) in fields {
                if r.from_field == field_name(f) {
                    to.push((r.to, r.to_field.clone(), *v));
                }
            }
        }
        let changes = if to.is_empty() {
            Changes::default()
        } else {
            self.cascade(&mut anim, LOAD_TIME + t.max(0.0), to, Vec::new(), None, None)
        };
        self.animation = anim;
        changes
    }

    /// Several events out of several event-graph nodes at `t`, in one cascade: what a physics host sends
    /// after a step. Events no ROUTE carries are left out.
    pub fn emit_all(&mut self, events: Vec<(u32, &'static str, Value)>, t: f64) -> Changes {
        let routed = |n: u32, f: &str| self.animation.routes.iter().any(|r| r.from == n && r.from_field == f);
        let events: Vec<_> = events
            .into_iter()
            .map(|(n, f, v)| (n, Cow::Borrowed(field_name(f)), v))
            .filter(|(n, f, _)| routed(*n, f))
            .collect();
        self.send(events, t)
    }

    /// The events that reached physics nodes since the last call, oldest first.
    pub fn take_physics_inputs(&mut self) -> Vec<(crate::physics::Part, &'static str, crate::physics::Input)> {
        let mut out = Vec::new();
        for n in &mut self.animation.nodes {
            if let AnimNode::Behaviour(Behaviour::Physics { part, inputs }) = n {
                out.extend(inputs.drain(..).map(|(f, v)| (*part, f, v)));
            }
        }
        out
    }

    /// Events leaving event-graph nodes at `t` (field names in normal form): run one cascade from them
    /// (clocks tick at `t` too, as in [`Scene::emit`]), and apply what it changes.
    pub(crate) fn send(&mut self, from: Vec<(u32, Cow<'static, str>, Value)>, t: f64) -> Changes {
        if from.is_empty() {
            return Changes::default();
        }
        let mut anim = std::mem::take(&mut self.animation);
        let changes = self.cascade(&mut anim, LOAD_TIME + t.max(0.0), Vec::new(), from, None, None);
        self.animation = anim;
        changes
    }

    /// The (DEF, field) pairs an SAI client means by `def.field`: through a PROTO
    /// instance's interface when `def` is one, else itself. Field in normal form.
    pub fn interface(&self, def: &str, field: &str) -> Vec<(String, String)> {
        let f = field_name(field);
        self.proto_fields
            .get(&(def.to_owned(), field.to_owned()))
            .or_else(|| self.proto_fields.get(&(def.to_owned(), f.to_owned())))
            .map(|v| v.iter().map(|(d, x)| (d.clone(), field_name(x).to_owned())).collect())
            .unwrap_or_else(|| vec![(def.to_owned(), f.to_owned())])
    }

    /// Send one event to `def.field` at `t`, as an SAI client's `setValue` would,
    /// run the cascade, and return every event it caused: (DEF, field, value).
    pub fn inject(&mut self, def: &str, field: &str, value: Value, t: f64) -> Vec<(String, String, Value)> {
        self.inject_with(def, field, value, t, None)
    }

    /// [`Scene::inject`] with a host, so an event that reaches a Script (also one
    /// inside a PROTO instance) is delivered to its guest.
    pub fn inject_with(
        &mut self,
        def: &str,
        field: &str,
        value: Value,
        t: f64,
        host: Option<&mut dyn ScriptHost>,
    ) -> Vec<(String, String, Value)> {
        let mut anim = std::mem::take(&mut self.animation);
        let mut to = Vec::new();
        for (d, f) in self.interface(def, field) {
            if let Some(i) = anim.names.iter().position(|n| *n == d) {
                to.push((i as u32, f, value));
            }
        }
        let mut trace = Vec::new();
        self.cascade(&mut anim, LOAD_TIME + t.max(0.0), to, Vec::new(), Some(&mut trace), host);
        let named = trace.into_iter().map(|(n, f, v)| (anim.names[n as usize].clone(), f, v)).collect();
        self.animation = anim;
        named
    }

    /// One frame at the absolute time `now` (seconds on the scene clock, where load is
    /// [`LOAD_TIME`]), with events sent to `def.field` delivered first, as if routed in. Returns
    /// every event the frame caused: (DEF, field in normal form, value). For conformance runners
    /// (see `tools/spec-run`); it runs the event cascade only, not streamed media or motion clips.
    pub fn step_traced(
        &mut self,
        now: f64,
        sends: &[(String, String, Value)],
        host: Option<&mut dyn ScriptHost>,
    ) -> (Changes, Vec<(String, String, Value)>) {
        // MF send values live in the pool: the caller clears last frame's lists before building them.
        let mut anim = std::mem::take(&mut self.animation);
        let mut to = Vec::new();
        for (def, field, value) in sends {
            for (d, f) in self.interface(def, field) {
                if let Some(i) = anim.names.iter().position(|n| *n == d) {
                    to.push((i as u32, f, *value));
                }
            }
        }
        let mut trace = Vec::new();
        let changes = self.cascade(&mut anim, now, to, Vec::new(), Some(&mut trace), host);
        let named = trace.into_iter().map(|(n, f, v)| (anim.names[n as usize].clone(), f, v)).collect();
        self.animation = anim;
        (changes, named)
    }

    /// What `def.field` reads as before any event reached or left it, from the node's own state:
    /// an SAI `getValue` at load. `None` where the engine keeps no such state (this is not general
    /// field reflection: Targets and fields a behaviour does not model are not answered).
    /// MF values are put in the pool, so read them before the caller clears it.
    pub fn initial_value(&mut self, def: &str, field: &str) -> Option<Value> {
        let (d, f) = self.interface(def, field).into_iter().next()?;
        let i = self.animation.names.iter().position(|n| *n == d)?;
        let b = match &self.animation.nodes[i] {
            // A RigidBody as its simulator last left it.
            AnimNode::Behaviour(Behaviour::Physics {
                part: crate::physics::Part::Body { collection, body }, ..
            }) => {
                let b = self.physics.get(*collection as usize)?.bodies.get(*body as usize)?;
                return Some(match f.as_str() {
                    "position" => Value::Vec3(b.now.position),
                    "orientation" => Value::Rotation(b.now.orientation),
                    "linearVelocity" => Value::Vec3(b.now.linear_velocity),
                    "angularVelocity" => Value::Vec3(b.now.angular_velocity),
                    "mass" => Value::Float(b.mass),
                    _ => return None,
                });
            }
            AnimNode::Behaviour(Behaviour::CollisionSensor { index }) if f == "isActive" => {
                return self.collision_sensors.get(*index as usize).map(|s| Value::Bool(s.active));
            }
            // A joint's outputs, as its simulator last read them.
            AnimNode::Behaviour(Behaviour::Physics {
                part: crate::physics::Part::Joint { collection, joint }, ..
            }) => {
                let j = self.physics.get(*collection as usize)?.joints.get(*joint as usize)?;
                return j.readings.iter().find(|(name, _)| *name == f).map(|(_, v)| *v);
            }
            AnimNode::Behaviour(b) => b.clone(),
            // DIS nodes keep their network state (isActive, the mode flags, …).
            AnimNode::Target(Target::Espdu(e)) => {
                let out = self.dis.espdus.get(*e as usize)?.get(&f)?;
                return Some(crate::dis::to_value(out, &mut self.animation.pool));
            }
            AnimNode::Target(Target::DisRadio(r)) => {
                let out = self.dis.radios.get(*r as usize)?.get(&f)?;
                return Some(crate::dis::to_value(out, &mut self.animation.pool));
            }
            // An HAnimMotion's playback (26.3.4).
            AnimNode::Target(Target::Motion(m)) => {
                let m = self.motions.get(*m as usize)?;
                return Some(match f.as_str() {
                    "frameCount" => Value::Int(m.frames as i32),
                    "frameIndex" => Value::Int(m.shown.map_or(m.index0, |s| s as i32)),
                    "elapsedTime" => Value::Time(m.elapsed),
                    "enabled" => Value::Bool(m.enabled),
                    "loop" => Value::Bool(m.looping),
                    _ => return None,
                });
            }
            // A Transform (or HAnimJoint) as it stands: what events and motions have made it.
            AnimNode::Target(Target::Transform { nodes, .. }) => {
                let Local::Trs(t) = &self.nodes.get(*nodes.first()? as usize)?.local else { return None };
                return Some(match f.as_str() {
                    "translation" => Value::Vec3(t.translation),
                    "rotation" => Value::Rotation(t.rotation),
                    "scale" => Value::Vec3(t.scale),
                    "center" => Value::Vec3(t.center),
                    _ => return None,
                });
            }
            _ => return None,
        };
        behaviour_initial(&b, &f, &mut self.animation.pool)
    }

    /// One cascade, then one more for each key still waiting: every key press is its own
    /// event cascade (a ROUTE fires once per cascade), at the same time.
    fn cascade(
        &mut self,
        anim: &mut Animation,
        now: f64,
        inject: Vec<(u32, String, Value)>,
        from: Vec<(u32, Cow<'static, str>, Value)>,
        mut trace: Option<&mut Vec<(u32, String, Value)>>,
        mut host: Option<&mut dyn ScriptHost>,
    ) -> Changes {
        // 🦀 Reborrow the host for each pass (`as_deref_mut` would tie it to the trait object's lifetime).
        fn again<'b>(h: &'b mut Option<&mut dyn ScriptHost>) -> Option<&'b mut dyn ScriptHost> {
            match h {
                Some(h) => Some(&mut **h),
                None => None,
            }
        }
        // The view rig steps first: sensors this timestamp see where a transition has brought the viewer.
        let mut from = from;
        from.extend(self.rig_step(anim, now));
        let mut stepped = self.motion_step(anim, now);
        from.extend(std::mem::take(&mut stepped.1));
        let mut changes = self.cascade_once(anim, now, inject, from, false, trace.as_deref_mut(), again(&mut host));
        changes.merge(stepped.0);
        while !anim.keys.is_empty() {
            changes.merge(self.cascade_once(
                anim,
                now,
                Vec::new(),
                Vec::new(),
                false,
                trace.as_deref_mut(),
                again(&mut host),
            ));
        }
        // TransformSensors (22.4.2): the target and the sensor's frame move by events, so they report
        // in the timestamp of the event that moved them, after this cascade's writes. What they send
        // runs on in the same timestamp (bounded, should their routes keep moving their own targets).
        // A Viewpoint bound in this timestamp starts the view rig's transition (a teleport lands now), and
        // ProximitySensors see the viewer where it now is.
        let mut bound = changes.viewpoint;
        for _ in 0..8 {
            let mut sensed = match bound.take() {
                Some(vp) => self.rig_bind(anim, vp as u32, now),
                None => Vec::new(),
            };
            let nodes = &self.nodes;
            sensed.extend(anim.sense_after(&|i| nodes.get(i as usize).map(|n| n.world), now));
            // HAnimMotions an event stepped (next, previous, frameIndex) show the new frame in its timestamp.
            let (moved, motion) = self.motion_step(anim, now);
            changes.merge(moved);
            sensed.extend(motion);
            // DIS outputs an event caused (a networkMode change's flags) go out in its timestamp.
            if !self.dis.is_empty() {
                let dis = self.dis.take_events().into_iter();
                sensed.extend(dis.map(|(n, f, v)| (n, Cow::Borrowed(f), crate::dis::to_value(v, &mut anim.pool))));
            }
            if sensed.is_empty() {
                break;
            }
            let more = self.cascade_once(anim, now, Vec::new(), sensed, true, trace.as_deref_mut(), again(&mut host));
            bound = more.viewpoint;
            changes.merge(more);
        }
        // Inlines loaded or unloaded in this cascade change after it (9.4.2): content is in place from the next.
        let asked = anim
            .nodes
            .iter()
            .any(|n| matches!(n, AnimNode::Behaviour(Behaviour::Inline { requests, .. }) if !requests.is_empty()));
        if asked {
            std::mem::swap(&mut self.animation, anim);
            if self.apply_inline_requests() {
                changes.scene = true;
                changes.transforms = true;
                changes.switches = true;
                changes.lights = true;
            }
            std::mem::swap(&mut self.animation, anim);
        }
        changes
    }

    /// Let the scene move the viewer itself: it starts at the bound Viewpoint, and binding another runs the
    /// NavigationInfo transition (23.4.4) and sends `transitionComplete`. Hosts that drive their own camera
    /// (and call [`Scene::set_viewer`]) leave this off.
    pub fn drive_viewer(&mut self) {
        let vp = self.viewpoints.get(self.bound_viewpoint()).cloned().unwrap_or_default();
        let rig = crate::navigate::ViewRig::at(vp.position, vp.orientation, vp.field_of_view);
        self.animation.viewer = Some(rig.viewer());
        self.animation.rig = Some(rig);
    }

    /// The view rig, when [`Scene::drive_viewer`] turned it on: a host's camera follows it while
    /// [`crate::navigate::ViewRig::progress`] is `Some`.
    pub fn view_rig(&self) -> Option<&crate::navigate::ViewRig> {
        self.animation.rig.as_ref()
    }

    /// Step the HAnimMotions to `now` (26.3.4): joints moved, and their events by event-graph node.
    fn motion_step(&mut self, anim: &Animation, now: f64) -> (Changes, Vec<(u32, Cow<'static, str>, Value)>) {
        let mut changes = Changes::default();
        if self.motions.is_empty() {
            return (changes, Vec::new());
        }
        let (moved, events) = self.step_motions(now);
        if moved {
            self.update_worlds();
            self.update_light_worlds();
            changes.transforms = true;
            changes.morphs |= self.pose_skins();
        }
        let node_of = |m: usize| {
            anim.nodes.iter().position(|n| matches!(n, AnimNode::Target(Target::Motion(k)) if *k as usize == m))
        };
        let out = events.into_iter().filter_map(|(m, f, v)| Some((node_of(m)? as u32, Cow::Borrowed(f), v))).collect();
        (changes, out)
    }

    /// Events of NavigationInfo nodes: `transitionComplete` TRUE.
    fn transition_complete(anim: &Animation) -> Vec<(u32, Cow<'static, str>, Value)> {
        (0..anim.nodes.len() as u32)
            .filter(|&i| matches!(anim.nodes[i as usize], AnimNode::Behaviour(Behaviour::NavigationInfo)))
            .map(|i| (i, Cow::Borrowed("transitionComplete"), Value::Bool(true)))
            .collect()
    }

    /// The view rig at `now`: where a transition in progress has got to, and its end.
    fn rig_step(&mut self, anim: &mut Animation, now: f64) -> Vec<(u32, Cow<'static, str>, Value)> {
        let Some(rig) = &mut anim.rig else { return Vec::new() };
        // At rest the rig follows a host's camera (Scene::set_view), so a transition starts where the user is.
        if rig.progress().is_none() {
            if let Some(v) = anim.viewer {
                (rig.position, rig.orientation) = (v.position, v.orientation);
            }
            return Vec::new();
        }
        let done = rig.step(now);
        anim.viewer = Some(rig.viewer());
        if done { Self::transition_complete(anim) } else { Vec::new() }
    }

    /// Viewpoint `vp` was bound at `now`: the rig goes there as the NavigationInfo says.
    fn rig_bind(&mut self, anim: &mut Animation, vp: u32, now: f64) -> Vec<(u32, Cow<'static, str>, Value)> {
        let Some(rig) = &mut anim.rig else { return Vec::new() };
        let Some(v) = self.viewpoints.get(vp as usize) else { return Vec::new() };
        if !v.jump {
            return Vec::new();
        }
        let mode = self.navigation.transition();
        let duration = self.navigation.transition_time;
        let done = rig.go(v.position, v.orientation, v.field_of_view, mode, duration, now);
        anim.viewer = Some(rig.viewer());
        if done { Self::transition_complete(anim) } else { Vec::new() }
    }

    #[allow(clippy::too_many_arguments)]
    fn cascade_once(
        &mut self,
        anim: &mut Animation,
        now: f64,
        inject: Vec<(u32, String, Value)>,
        from: Vec<(u32, Cow<'static, str>, Value)>,
        // A follow-up pass in a timestamp already run: only `from` flows (no sensors, clocks or followers).
        follow_up: bool,
        mut trace: Option<&mut Vec<(u32, String, Value)>>,
        mut host: Option<&mut dyn ScriptHost>,
    ) -> Changes {
        let mut changes = Changes::default();
        // Environmental and keyboard sensors look at the scene as it is (sent after the clocks).
        let nodes = &self.nodes;
        let mut sensed =
            if follow_up { Vec::new() } else { anim.sense(&|i| nodes.get(i as usize).map(|n| n.world), now) };
        // Pick sensors test their geometry against the shapes where they are now.
        for (i, node) in anim.nodes.iter_mut().enumerate().filter(|_| !follow_up) {
            if let AnimNode::Behaviour(Behaviour::Pick(p)) = node {
                let world = nodes.get(p.node as usize).map_or(Mat4::IDENTITY, |n| n.world);
                for (f, v) in p.sense(&self.draws, world) {
                    let v = match v {
                        crate::picking::Picked::Bool(b) => Value::Bool(b),
                        crate::picking::Picked::Points(points) => anim.pool.list(List::Vec3(points)),
                    };
                    sensed.push((i as u32, Cow::Borrowed(f), v));
                }
            }
        }
        // Routes by (source node, source field). (Out of `anim` while events flow: delivery changes the rest.)
        let all_routes = std::mem::take(&mut anim.routes);
        // 19775-1 4.4.8.2: a route that repeats another's path is ignored (field names are in
        // normal form, so `set_x` / `x` / `x_changed` name one path).
        let mut by_source: HashMap<(u32, &str), Vec<usize>> = HashMap::new();
        for (i, r) in all_routes.iter().enumerate() {
            let same = |&j: &usize| all_routes[j].to == r.to && all_routes[j].to_field == r.to_field;
            let list = by_source.entry((r.from, r.from_field.as_str())).or_default();
            if !list.iter().any(same) {
                list.push(i);
            }
        }
        // 4.4.8.3: a field sends at most one event per timestamp, the first; that also ends
        // loops (4.4.8.4). Fan-in still delivers every event that reaches an input (4.4.8.5).
        let mut sent: HashSet<(u32, Cow<'static, str>)> = HashSet::new();
        let mut queue: VecDeque<(u32, Cow<'static, str>, Value)> = VecDeque::new();
        let mut writes: Vec<(u32, String, Value)> = Vec::new();
        // A follow-up pass has done all this already in this timestamp.
        if !follow_up {
            // Events Scripts raised before the cascade (their tick) start it, like sensors.
            if let Some(h) = host.as_deref_mut() {
                let created_base = self.created.len() + anim.created.len();
                let mut ctx = EventCtx::new(&mut anim.pool, self, &anim.nodes, created_base);
                let pending = h.take_pending_with(&mut ctx);
                let direct = std::mem::take(&mut ctx.direct);
                let (created, structure) = (std::mem::take(&mut ctx.created), std::mem::take(&mut ctx.structure));
                anim.created.extend(created);
                anim.edits.extend(structure);
                for (node, field, value) in pending {
                    queue.push_back((node, Cow::Owned(field), value));
                }
                for (n, f, v) in direct {
                    deliver_plain(anim, (n, &f, v), now, &mut queue, &mut writes);
                }
            }

            // 1. Clocks tick.
            for (i, node) in anim.nodes.iter_mut().enumerate() {
                if let AnimNode::Behaviour(Behaviour::TimeSensor {
                    cycle,
                    looping,
                    start,
                    stop,
                    enabled,
                    active,
                    finished,
                    timing,
                }) = node
                {
                    let i = i as u32;
                    let cycle = cycle.max(1e-6);
                    if !*active {
                        timing.shift = 0.0;
                    }
                    let begun = phase_origin(*start) + timing.shift;
                    let last = std::mem::replace(&mut timing.last, now);
                    // 19775-1 8.2.4: active from startTime until stopTime (when stopTime > startTime) or,
                    // without loop, until one cycle of *active* time has passed (pauses do not count).
                    let window = *enabled && now >= *start && (*stop <= *start || now < *stop);
                    if !*active {
                        // Paused time is counted from activation on.
                        timing.paused = false;
                        timing.paused_for = 0.0;
                        timing.cycle_n = -1;
                    }
                    // Pause and resume take effect only while active.
                    if *active && window {
                        let t = &mut **timing;
                        // 8.2.4.4: the clock stops (and starts again) at the tick that sees it, and
                        // pauseTime_changed (resumeTime_changed) reports that moment.
                        if !t.paused && t.pause <= now && t.pause > t.resume && t.pause >= begun {
                            (t.paused, t.paused_since, t.pause) = (true, now, now);
                            queue.push_back((i, Cow::Borrowed("isPaused"), Value::Bool(true)));
                            queue.push_back((i, Cow::Borrowed("pauseTime"), Value::Time(now)));
                        } else if t.paused && t.resume <= now && t.resume > t.pause {
                            t.paused = false;
                            t.paused_for += (now - t.paused_since).max(0.0);
                            t.resume = now;
                            queue.push_back((i, Cow::Borrowed("isPaused"), Value::Bool(false)));
                            queue.push_back((i, Cow::Borrowed("resumeTime"), Value::Time(now)));
                        }
                    }
                    let paused_total = timing.paused_total(now);
                    let since_start = now - *start - paused_total;
                    let since_origin = now - begun - paused_total;
                    // 19775-1 8.2.4.3: a run ends at stopTime (when after startTime) or, with loop FALSE,
                    // at the end of the cycle in progress. The final events are those of that moment.
                    let boundary = (timing.cycle_n.max(0) + 1) as f64 * cycle;
                    let by_cycle =
                        (*active && !*looping && since_origin >= boundary).then_some(begun + paused_total + boundary);
                    let by_stop = (*active && *stop > *start && now >= *stop).then_some(*stop);
                    let end = match (by_stop, by_cycle) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };
                    if let Some(t) = end {
                        queue.push_back((i, Cow::Borrowed("time"), Value::Time(t)));
                        // At the end of a cycle the fraction is 1 whatever the rounding of the times: at 1e9 s an
                        // f64 has steps of 1e-7 s, and a hair past the end would read as a hair past 0.
                        let f = if by_cycle == Some(t) { 1.0 } else { cycle_fraction(t - begun - paused_total, cycle) };
                        queue.push_back((i, Cow::Borrowed("fraction"), Value::Float(f as f32)));
                        queue.push_back((
                            i,
                            Cow::Borrowed("elapsedTime"),
                            Value::Time(t - timing.activated - paused_total),
                        ));
                        if std::mem::take(&mut timing.paused) {
                            queue.push_back((i, Cow::Borrowed("isPaused"), Value::Bool(false)));
                        }
                        queue.push_back((i, Cow::Borrowed("isActive"), Value::Bool(false)));
                        *active = false;
                        *finished = *start;
                        continue;
                    }
                    // An active sensor runs until `end` says otherwise; an inactive one starts only
                    // inside a run (a loop, or the one cycle after startTime).
                    let running = window && (*active || *looping || since_start < cycle);
                    if running && !*active {
                        timing.activated = now;
                    }
                    if running && !timing.paused {
                        let elapsed = now - timing.activated - paused_total;
                        // 19775-1 8.4.1: f = fract((now - startTime) / cycle), except that a
                        // cycle boundary after the start sends 1, not 0.
                        let fraction = cycle_fraction(since_origin, cycle);
                        // cycleTime: at activation and at the start of each later cycle, with the
                        // time that cycle began.
                        let n = (since_origin / cycle).floor() as i64;
                        if n != timing.cycle_n {
                            timing.cycle_n = n;
                            let began = begun + paused_total + n as f64 * cycle;
                            queue.push_back((i, Cow::Borrowed("cycleTime"), Value::Time(began)));
                        }
                        queue.push_back((i, Cow::Borrowed("fraction"), Value::Float(fraction as f32)));
                        queue.push_back((i, Cow::Borrowed("elapsedTime"), Value::Time(elapsed)));
                        queue.push_back((i, Cow::Borrowed("time"), Value::Time(now)));
                    } else if !*looping
                        && *enabled
                        && *start >= LOAD_TIME
                        && since_start >= cycle
                        && (*stop <= *start || *start + cycle + paused_total <= *stop)
                        && *finished != *start
                        && *start > last
                    {
                        // A one-shot cycle ended (maybe between two frames far apart): X3D sends
                        // fraction 1 last. Not when stopTime cut the cycle short.
                        *finished = *start;
                        queue.push_back((i, Cow::Borrowed("fraction"), Value::Float(1.0)));
                        queue.push_back((i, Cow::Borrowed("elapsedTime"), Value::Time(cycle)));
                    }
                    if running != *active {
                        *active = running;
                        if !running && std::mem::take(&mut timing.paused) {
                            queue.push_back((i, Cow::Borrowed("isPaused"), Value::Bool(false)));
                        }
                        queue.push_back((i, Cow::Borrowed("isActive"), Value::Bool(running)));
                    }
                }
            }

            // Viewpoints bound since the last frame announce it; LoadSensors say what loaded.
            for (i, node) in anim.nodes.iter_mut().enumerate() {
                match node {
                    AnimNode::Behaviour(Behaviour::Viewpoint { pending, index }) if *pending => {
                        *pending = false;
                        if anim.viewpoint_stack.is_empty() {
                            anim.viewpoint_stack.push(*index);
                        }
                        queue.push_back((i as u32, Cow::Borrowed("bindTime"), Value::Time(now)));
                        queue.push_back((i as u32, Cow::Borrowed("isBound"), Value::Bool(true)));
                    }
                    // An outcome only when everything watched has loaded or one child has failed (9.4.3).
                    AnimNode::Behaviour(Behaviour::LoadSensor { watch, pending, .. }) if *pending => {
                        *pending = false;
                        let i = i as u32;
                        let states = self.watched_states(watch);
                        match crate::inline::outcome(states).filter(|_| !watch.is_empty()) {
                            Some(true) => {
                                queue.push_back((i, Cow::Borrowed("isLoaded"), Value::Bool(true)));
                                queue.push_back((i, Cow::Borrowed("progress"), Value::Float(1.0)));
                                queue.push_back((i, Cow::Borrowed("loadTime"), Value::Time(now)));
                            }
                            Some(false) => queue.push_back((i, Cow::Borrowed("isLoaded"), Value::Bool(false))),
                            None if watch.is_empty() => {
                                queue.push_back((i, Cow::Borrowed("isLoaded"), Value::Bool(false)));
                            }
                            None => {}
                        }
                    }
                    _ => {}
                }
            }

            // Viewpoints the user picked (Tab, an Anchor) are bound like a set_bind TRUE.
            for vp in std::mem::take(&mut anim.user_binds) {
                anim.bind(vp, true, now, &mut queue);
            }
            anim.rebound = None;

            // Environmental and keyboard sensors.
            queue.extend(sensed);

            // Pointer events (one press or release per cascade: each is its own timestamp).
            for input in std::mem::take(&mut anim.inputs) {
                let (Input::Press(i) | Input::Release(i)) = input;
                let Some(AnimNode::Behaviour(Behaviour::TouchSensor { enabled: true, over, active, .. })) =
                    anim.nodes.get_mut(i as usize)
                else {
                    continue;
                };
                match input {
                    Input::Press(_) => {
                        if !std::mem::replace(over, true) {
                            queue.push_back((i, Cow::Borrowed("isOver"), Value::Bool(true)));
                        }
                        if !std::mem::replace(active, true) {
                            queue.push_back((i, Cow::Borrowed("isActive"), Value::Bool(true)));
                        }
                    }
                    Input::Release(_) => {
                        if std::mem::replace(active, false) {
                            queue.push_back((i, Cow::Borrowed("isActive"), Value::Bool(false)));
                            if *over {
                                queue.push_back((i, Cow::Borrowed("touchTime"), Value::Time(now)));
                            }
                        }
                    }
                }
            }
        }

        // Events sensors sent (Scene::pointer, Scene::emit) leave their nodes like any other.
        queue.extend(from);

        // 2. Events flow along routes until nothing new happens.
        // Scripts that received events this timestamp, in the order they first did.
        let mut scripted: Vec<u32> = Vec::new();
        // Events from outside (SAI) arrive first, as if routed in.
        for (to, field, value) in inject {
            if matches!(anim.nodes.get(to as usize), Some(AnimNode::Behaviour(Behaviour::Script { .. })))
                && !scripted.contains(&to)
            {
                scripted.push(to);
            }
            deliver(self, anim, reborrow(&mut host), (to, &field, value), now, &mut queue, &mut writes);
        }
        // Followers glide one frame on (39.2: after this timestamp's inputs, which may hold the
        // step or start a transition in its place).
        for (i, node) in anim.nodes.iter_mut().enumerate().filter(|_| !follow_up) {
            match node {
                AnimNode::Behaviour(Behaviour::Follower(f)) => {
                    for (field, v) in f.tick(now) {
                        queue.push_back((i as u32, Cow::Borrowed(field), v));
                    }
                }
                AnimNode::Behaviour(Behaviour::MfFollower(f)) => {
                    let kind = f.kind();
                    let out = f.tick(now);
                    mf_follower_events(i as u32, kind, out, &mut anim.pool, &mut queue);
                }
                _ => {}
            }
        }
        loop {
            while let Some((from, field, value)) = queue.pop_front() {
                if !sent.insert((from, field.clone())) {
                    continue;
                }
                if let Some(t) = trace.as_deref_mut() {
                    t.push((from, field.to_string(), value));
                }
                let Some(routes) = by_source.get(&(from, &*field)) else {
                    continue;
                };
                for &ri in routes {
                    changes.events += 1;
                    let route = &all_routes[ri];
                    if matches!(anim.nodes.get(route.to as usize), Some(AnimNode::Behaviour(Behaviour::Script { .. })))
                        && !scripted.contains(&route.to)
                    {
                        scripted.push(route.to);
                    }
                    deliver(
                        self,
                        anim,
                        reborrow(&mut host),
                        (route.to, &route.to_field, value),
                        now,
                        &mut queue,
                        &mut writes,
                    );
                }
            }
            // Then each of them runs eventsProcessed once; its events flow on in the same timestamp
            // (a Script that only they reach gets its own eventsProcessed in the next round).
            let Some(h) = host.as_deref_mut() else { break };
            if scripted.is_empty() {
                break;
            }
            for node in std::mem::take(&mut scripted) {
                let created_base = self.created.len() + anim.created.len();
                let mut ctx = EventCtx::new(&mut anim.pool, self, &anim.nodes, created_base);
                let out = h.events_processed_with(node, now, &mut ctx);
                let direct = std::mem::take(&mut ctx.direct);
                let (created, structure) = (std::mem::take(&mut ctx.created), std::mem::take(&mut ctx.structure));
                anim.created.extend(created);
                anim.edits.extend(structure);
                for (o, v) in out {
                    queue.push_back((node, Cow::Owned(o), v));
                }
                for (n, f, v) in direct {
                    deliver_plain(anim, (n, &f, v), now, &mut queue, &mut writes);
                }
            }
        }

        drop(by_source);
        anim.routes = all_routes;
        changes.viewpoint = anim.rebound.take().map(|v| v as usize);

        // 3. Targets apply what reached them.
        for (to, field, value) in writes {
            if set_pick_points(anim, to, &field, value) {
                continue;
            }
            if let AnimNode::Target(target) = &mut anim.nodes[to as usize] {
                self.apply(target, &field, value, &mut changes, &anim.pool);
            }
        }
        if changes.transforms {
            self.update_worlds();
        }
        if changes.transforms || changes.lights {
            self.update_light_worlds();
        }
        if (changes.transforms || changes.morphs) && !self.skins.is_empty() {
            changes.morphs |= self.pose_skins();
        }
        // Children Scripts added or removed: spliced in (or hidden) last, so their ROUTEs run from the next cascade.
        if !anim.created.is_empty() || !anim.edits.is_empty() {
            let (texts, edits) = (std::mem::take(&mut anim.created), std::mem::take(&mut anim.edits));
            let s = self.apply_structure(anim, texts, edits);
            if s.transforms {
                self.update_worlds();
                self.update_light_worlds();
            }
            changes.merge(s);
        }
        changes
    }

    fn apply(&mut self, target: &mut Target, field: &str, v: Value, changes: &mut Changes, pool: &Pool) {
        match target {
            Target::Transform { visible, .. } | Target::Visible(visible) if field == "visible" => {
                if let Some(b) = v.boolean() {
                    for &id in visible.iter() {
                        self.switches[id as usize] = if b { 0 } else { -1 };
                    }
                    changes.switches |= !visible.is_empty();
                }
            }
            Target::Visible(_) => {}
            Target::Transform { nodes, .. } => {
                for &n in nodes.iter() {
                    let node = &mut self.nodes[n as usize];
                    let Local::Trs(trs) = &mut node.local else {
                        continue;
                    };
                    let ok = match field {
                        "translation" => v.vec3().map(|x| trs.translation = x),
                        "rotation" => v.rotation().map(|x| trs.rotation = x),
                        "scale" => v.vec3().map(|x| trs.scale = x),
                        "center" => v.vec3().map(|x| trs.center = x),
                        "scaleOrientation" => v.rotation().map(|x| trs.scale_orientation = x),
                        _ => None,
                    };
                    changes.transforms |= ok.is_some();
                }
            }
            Target::Material(ids) => {
                for &id in ids.iter() {
                    let m = &mut self.materials[id as usize];
                    let ok = match field {
                        "emissiveColor" => v.vec3().map(|c| {
                            m.emissive = c;
                            if m.unlit {
                                m.diffuse = c;
                            }
                        }),
                        "diffuseColor" | "baseColor" => v.vec3().map(|c| m.diffuse = c),
                        "specularColor" => v.vec3().map(|c| m.specular = c),
                        "transparency" => v.float().map(|x| m.transparency = x.clamp(0.0, 1.0)),
                        "metallic" => v.float().zip(m.pbr.as_mut()).map(|(x, p)| p.metallic = x.clamp(0.0, 1.0)),
                        "roughness" => v.float().zip(m.pbr.as_mut()).map(|(x, p)| p.roughness = x.clamp(0.0, 1.0)),
                        "shininess" => v.float().map(|x| m.shininess = x),
                        "ambientIntensity" => v.float().map(|x| m.ambient_intensity = x),
                        // TwoSidedMaterial's back.
                        "separateBackColor" => v.boolean().zip(m.back.as_mut()).map(|(x, b)| b.separate = x),
                        "backDiffuseColor" => v.vec3().zip(m.back.as_mut()).map(|(c, b)| b.diffuse = c),
                        "backEmissiveColor" => v.vec3().zip(m.back.as_mut()).map(|(c, b)| b.emissive = c),
                        "backSpecularColor" => v.vec3().zip(m.back.as_mut()).map(|(c, b)| b.specular = c),
                        "backShininess" => v.float().zip(m.back.as_mut()).map(|(x, b)| b.shininess = x.clamp(0.0, 1.0)),
                        "backAmbientIntensity" => {
                            v.float().zip(m.back.as_mut()).map(|(x, b)| b.ambient_intensity = x.clamp(0.0, 1.0))
                        }
                        "backTransparency" => {
                            v.float().zip(m.back.as_mut()).map(|(x, b)| b.transparency = x.clamp(0.0, 1.0))
                        }
                        _ => None,
                    };
                    changes.materials |= ok.is_some();
                }
                if changes.materials {
                    self.sync_draw_materials(ids);
                }
            }
            Target::Light(ids) => {
                for &id in ids.iter() {
                    let l = &mut self.lights[id as usize];
                    let ok = match field {
                        "color" => v.vec3().map(|c| l.color = c),
                        "intensity" => v.float().map(|x| l.intensity = x),
                        "ambientIntensity" => v.float().map(|x| l.ambient_intensity = x),
                        "on" => v.boolean().map(|b| l.on = b),
                        "location" => v.vec3().map(|p| match &mut l.local {
                            LightKind::Point { location, .. } | LightKind::Spot { location, .. } => *location = p,
                            LightKind::Directional { .. } => {}
                        }),
                        "direction" => v.vec3().map(|d| match &mut l.local {
                            LightKind::Directional { direction } | LightKind::Spot { direction, .. } => *direction = d,
                            LightKind::Point { .. } => {}
                        }),
                        _ => None,
                    };
                    changes.lights |= ok.is_some();
                }
            }
            Target::Switch(ids) => {
                if let ("whichChoice", Some(choice)) = (field, v.int()) {
                    for &id in ids.iter() {
                        self.switches[id as usize] = choice;
                    }
                    changes.switches = true;
                }
            }
            Target::TextureTransform { materials, fields } => {
                let ok = match field {
                    "translation" => v.vec2().map(|x| fields.translation = x),
                    "scale" => v.vec2().map(|x| fields.scale = x),
                    "center" => v.vec2().map(|x| fields.center = x),
                    "rotation" => v.float().map(|x| fields.rotation = x),
                    _ => None,
                };
                if ok.is_some() {
                    let m = fields.matrix();
                    for &id in materials.iter() {
                        self.materials[id as usize].texture_matrix = m;
                    }
                    self.sync_draw_materials(materials);
                    changes.materials = true;
                }
            }
            Target::TextureTransform3D { materials, fields } => {
                let ok = match field {
                    "translation" => v.vec3().map(|x| fields.translation = x),
                    "scale" => v.vec3().map(|x| fields.scale = x),
                    "center" => v.vec3().map(|x| fields.center = x),
                    "rotation" => v.rotation().map(|x| fields.rotation = x),
                    _ => None,
                };
                if ok.is_some() {
                    let m = fields.matrix();
                    for &id in materials.iter() {
                        self.materials[id as usize].texture_matrix = m;
                    }
                    self.sync_draw_materials(materials);
                    changes.materials = true;
                }
            }
            Target::Shader(fields) => {
                if let Some((_, id)) = fields.iter().find(|(name, _)| name == field) {
                    self.shader_fields[*id as usize] = v;
                    changes.shader_fields = true;
                }
            }
            // New points (an MFVec3f: a CoordinateInterpolator's row, a Script's array). A bare fraction is
            // still blended from the rows the morph copied at load, for hosts that send one.
            // Applied by set_pick_points before it gets here.
            Target::PickGeometry { .. } => {}
            Target::Pickable { draws, on } => {
                if let (true, Some(b)) = (field == "pickable", v.boolean())
                    && b != *on
                {
                    *on = b;
                    for &(a, z) in draws.iter() {
                        for d in &mut self.draws[a as usize..z as usize] {
                            d.unpickable = if b { d.unpickable.saturating_sub(1) } else { d.unpickable + 1 };
                        }
                    }
                }
            }
            Target::Coordinate(m) => {
                let Some(morph) = self.morphs.get_mut(*m as usize) else { return };
                match (field, pool.get(v)) {
                    // MFVec3f: new points (from a Script, or any MF source).
                    ("point", Some(List::Vec3(points))) => changes.morphs |= morph.set_points(points),
                    _ => {
                        if let (true, Some(f)) = (field == "point", v.float()) {
                            changes.morphs |= morph.blend(f);
                        }
                    }
                }
            }
            Target::Text { morph, layout, capacity } => {
                match (field, v) {
                    // An SFString (Text.string is MFString: a newline starts the next line).
                    ("string", Value::Str(i)) => {
                        let text = pool.strings.get(i as usize).map_or("", String::as_str);
                        layout.strings = text.split('\n').map(str::to_owned).collect();
                    }
                    ("string", v @ Value::List(_)) => match pool.get(v) {
                        Some(List::Str(lines)) => layout.strings.clone_from(lines),
                        _ => return,
                    },
                    ("maxExtent", v) => match v.float() {
                        Some(x) => layout.max_extent = x,
                        None => return,
                    },
                    _ => return,
                }
                let Some(m) = self.morphs.get_mut(*morph as usize) else { return };
                let (vertices, fits) = layout.fixed_vertices(*capacity as usize);
                if !fits {
                    log::warn!("Text {}: more than {capacity} triangles; the rest is cut", m.def);
                }
                m.vertices = vertices;
                m.generation += 1;
                changes.morphs = true;
            }
            Target::Displacer { skin, index } => {
                let (Some(w), Some(skin)) = (v.float(), self.skins.get_mut(*skin as usize)) else { return };
                if let Some(d) = skin.displacers.get_mut(*index as usize) {
                    d.weight = w;
                    skin.dirty = true;
                    changes.morphs = true; // posed at the end of the cascade
                }
            }
            Target::Motion(m) => {
                if let Some(m) = self.motions.get_mut(*m as usize) {
                    m.receive(field, v);
                }
            }
            Target::Pose(p) => {
                changes.transforms |= self.pose_event(*p as usize, field, v);
            }
            Target::Movie(m) => {
                if let Some(m) = self.movies.get_mut(*m as usize) {
                    m.receive(field, v);
                }
            }
            Target::Espdu(i) => {
                let (text, list) = (pool.text(v), pool.get(v));
                let Some(e) = self.dis.espdus.get_mut(*i as usize) else { return };
                if field == "visible" {
                    return;
                }
                if e.set(field, v, text, list) {
                    for &n in &e.nodes {
                        if let Local::Trs(trs) = &mut self.nodes[n as usize].local {
                            trs.translation = e.translation;
                            trs.rotation = e.rotation;
                        }
                    }
                    changes.transforms |= !e.nodes.is_empty();
                } else {
                    for &n in &e.nodes {
                        if let Local::Trs(trs) = &mut self.nodes[n as usize].local {
                            let ok = match field {
                                "scale" => v.vec3().map(|x| trs.scale = x),
                                "center" => v.vec3().map(|x| trs.center = x),
                                "scaleOrientation" => v.rotation().map(|x| trs.scale_orientation = x),
                                _ => None,
                            };
                            changes.transforms |= ok.is_some();
                        }
                    }
                }
            }
            Target::DisRadio(i) => {
                let (text, list) = (pool.text(v), pool.get(v));
                if let Some(r) = self.dis.radios.get_mut(*i as usize) {
                    r.set(field, v, text, list);
                }
            }
            Target::DisManager(_) => {}
            Target::Sound(def) => {
                let text = crate::sound::value_text(v, pool);
                self.sound_event(def, field, text);
            }
            Target::GeoLocation { nodes, system, coords } => {
                if let (Some(c), "geoCoords") = (v.vec3d(), field) {
                    *coords = c;
                    let frame = self.geo.unwrap_or(crate::geo::GeoFrame::new(glam::DVec3::ZERO, false));
                    let m = frame.local_matrix(system.to_geocentric(c));
                    for &n in nodes.iter() {
                        self.nodes[n as usize].local = Local::Fixed(m);
                    }
                    changes.transforms |= !nodes.is_empty();
                }
            }
        }
    }

    /// Write one field of event-graph node `node`, as an SAI client would: no ROUTE, no clock. An editor outside the scene
    /// (a live link) uses it. World matrices are not recomputed: call [`Scene::finish_edits`] once after a batch.
    pub fn set_field(&mut self, node: u32, field: &str, v: Value) -> Changes {
        let mut changes = Changes::default();
        let mut anim = std::mem::take(&mut self.animation);
        if set_pick_points(&mut anim, node, field, v) {
        } else if let Some(AnimNode::Target(target)) = anim.nodes.get_mut(node as usize) {
            self.apply(target, field, v, &mut changes, &anim.pool);
        }
        self.animation = anim;
        changes
    }

    /// Recompute what a batch of [`Scene::set_field`] calls moved.
    pub fn finish_edits(&mut self, changes: &Changes) {
        if changes.transforms {
            self.update_worlds();
        }
        if changes.transforms || changes.lights {
            self.update_light_worlds();
        }
    }

    /// Bind viewpoint `index` (as the user switching to it would): ROUTEs
    /// from its `bindTime` fire on the next [`Scene::advance`].
    pub fn bind_viewpoint(&mut self, index: usize) {
        self.animation.user_binds.push(index as u32);
    }

    /// The Viewpoint on top of the binding stack (an index into `Scene::viewpoints`).
    pub fn bound_viewpoint(&self) -> usize {
        self.animation.viewpoint_stack.last().map_or(0, |&v| v as usize)
    }

    /// Queue a pointer event for the next [`Scene::advance`].
    pub fn input(&mut self, input: Input) {
        self.animation.inputs.push(input);
    }

    /// The button goes down on TouchSensor `sensor` (an index into the event graph).
    pub fn press(&mut self, sensor: u32) {
        self.input(Input::Press(sensor));
    }

    /// The button comes up on TouchSensor `sensor`.
    pub fn release(&mut self, sensor: u32) {
        self.input(Input::Release(sensor));
    }

    /// A click at `t` seconds after loading on every sensor in `sensors`: a
    /// press cascade, then a release cascade (so `isActive` TRUE and FALSE and
    /// `touchTime` are separate timestamps, as two DOM events are in a browser).
    pub fn click(&mut self, sensors: &[u32], t: f64) -> Changes {
        for &s in sensors {
            self.press(s);
        }
        let mut c = self.advance(t);
        for &s in sensors {
            self.release(s);
        }
        let r = self.advance(t);
        c.transforms |= r.transforms;
        c.materials |= r.materials;
        c.lights |= r.lights;
        c.switches |= r.switches;
        c.shader_fields |= r.shader_fields;
        c.morphs |= r.morphs;
        c.scene |= r.scene;
        c.events += r.events;
        c
    }

    /// The TouchSensors a click on the geometry of the node `DEF`ed `group`
    /// activates: those whose parent is `group` or, failing that, the ones
    /// nearest to it inside it. X3D activates only the lowest sensors on the
    /// picked path, and every sensor at that level.
    pub fn touch_sensors(&self, group: &str) -> Vec<u32> {
        let depth = |groups: &[String]| groups.iter().position(|g| g == group);
        let found: Vec<(u32, usize)> = (self.animation.nodes.iter().enumerate())
            .filter_map(|(i, n)| match n {
                AnimNode::Behaviour(Behaviour::TouchSensor { groups, .. }) => Some((i as u32, depth(groups)?)),
                _ => None,
            })
            .collect();
        let Some(lowest) = found.iter().map(|&(_, d)| d).min() else {
            return Vec::new();
        };
        found.into_iter().filter(|&(_, d)| d == lowest).map(|(i, _)| i).collect()
    }

    /// The event-graph node `DEF`ed `name` (the first, across Inlines).
    pub fn anim_node(&self, name: &str) -> Option<&AnimNode> {
        let i = self.animation.names.iter().position(|n| n == name)?;
        self.animation.nodes.get(i)
    }

    /// Copy changed materials into the draws that use them, so `draw.material`
    /// is always the live value.
    fn sync_draw_materials(&mut self, ids: &[u32]) {
        for d in &mut self.draws {
            if ids.contains(&d.material_id) {
                d.material = self.materials[d.material_id as usize].clone();
            }
        }
    }

    /// Recompute every node's world matrix (parents first), then the draws'.
    pub fn update_worlds(&mut self) {
        for i in 0..self.nodes.len() {
            let local = self.nodes[i].local_matrix();
            let parent = self.nodes[i].parent.map_or(Mat4::IDENTITY, |p| self.nodes[p as usize].world);
            self.nodes[i].world = parent * local;
        }
        for d in &mut self.draws {
            d.transform = self.nodes[d.node as usize].world;
        }
    }

    /// Turn every Billboard to face a viewer at `eye` whose up is `up` (world space), 19775-1 10.4.1:
    /// about its `axisOfRotation` so its local +Z points as near the viewer as it can, or, with a zero
    /// axis, whole, +Z toward the viewer and +Y along the viewer's up. True if any turned.
    pub fn face_billboards(&mut self, eye: Vec3, up: Vec3) -> bool {
        let mut turned = false;
        for i in 0..self.nodes.len() {
            let Local::Billboard { axis, rotation } = self.nodes[i].local else { continue };
            let parent = self.nodes[i].parent.map_or(Mat4::IDENTITY, |p| self.nodes[p as usize].world);
            let inv = parent.inverse();
            let to_viewer = inv.transform_point3(eye);
            let new = billboard_rotation(axis, to_viewer, inv.transform_vector3(up)).unwrap_or(rotation);
            if new.abs_diff_eq(rotation, 1e-6) {
                continue;
            }
            self.nodes[i].local = Local::Billboard { axis, rotation: new };
            turned = true;
        }
        if turned {
            self.update_worlds();
            self.update_light_worlds();
        }
        turned
    }

    /// Whether any Billboard needs the viewer's pose.
    pub fn has_billboards(&self) -> bool {
        self.nodes.iter().any(|n| matches!(n.local, Local::Billboard { .. }))
    }

    /// Lights are stored in their node's space; place them in the world.
    pub fn update_light_worlds(&mut self) {
        for l in &mut self.lights {
            let m = self.nodes[l.node as usize].world;
            l.kind = l.local_in(&m);
        }
    }

    /// Is this draw on the chosen side of every Switch it sits under?
    pub fn switched_on(&self, guards: &[crate::scene::SwitchGuard]) -> bool {
        guards.iter().all(|g| self.switches[g.switch as usize] == g.child as i32)
    }
}

/// The turn that faces a Billboard's +Z toward `to_viewer` (both in its parent's space). `None` when the
/// viewer is on the axis (any turn would do: keep the last).
pub fn billboard_rotation(axis: Vec3, to_viewer: Vec3, up: Vec3) -> Option<Quat> {
    if axis.length_squared() < 1e-12 {
        // Screen-aligned: Z toward the viewer, Y along the viewer's up.
        let z = to_viewer.try_normalize()?;
        let y = (up - z * up.dot(z)).try_normalize().or_else(|| z.any_orthonormal_vector().into())?;
        let x = y.cross(z);
        return Some(Quat::from_mat3(&glam::Mat3::from_cols(x, y, z)).normalize());
    }
    let a = axis.normalize();
    let v = (to_viewer - a * to_viewer.dot(a)).try_normalize()?;
    let z0 = (Vec3::Z - a * a.z).try_normalize()?;
    let angle = a.dot(z0.cross(v)).atan2(z0.dot(v));
    Some(Quat::from_axis_angle(a, angle))
}

type Queue = VecDeque<(u32, Cow<'static, str>, Value)>;

/// 🦀 Lend the host out again (`as_deref_mut` would tie the loan to the trait object's own lifetime).
fn reborrow<'b>(h: &'b mut Option<&mut dyn ScriptHost>) -> Option<&'b mut dyn ScriptHost> {
    match h {
        Some(h) => Some(&mut **h),
        None => None,
    }
}

/// One event arrives at a node that is not a Script: a Behaviour reacts, a Target keeps it for step 3.
fn deliver_plain(
    anim: &mut Animation,
    (to, field, value): (u32, &str, Value),
    now: f64,
    queue: &mut Queue,
    writes: &mut Vec<(u32, String, Value)>,
) {
    match anim.nodes.get_mut(to as usize) {
        Some(AnimNode::Behaviour(Behaviour::Script { .. })) | None => {}
        Some(AnimNode::Behaviour(Behaviour::MfFollower(f))) => {
            let kind = f.kind();
            let items = fvs_of(anim.pool.get(value), kind);
            let out = f.receive(field, &items, value, now);
            mf_follower_events(to, kind, out, &mut anim.pool, queue);
        }
        Some(AnimNode::Behaviour(Behaviour::Viewpoint { index, .. })) if field == "bind" => {
            if let Some(on) = value.boolean() {
                let index = *index;
                anim.bind(index, on, now, queue);
            }
        }
        Some(AnimNode::Behaviour(b)) => {
            for (out, v) in receive(b, field, value, now, &mut anim.pool) {
                queue.push_back((to, Cow::Borrowed(out), v));
            }
        }
        // A NaN or infinity (a Script's 0/0, a follower fed one) would poison the node's world
        // matrix, every bounding box above it and the camera framed from them. The event is
        // dropped at the scene's edge, once per node and field in the log, and the node keeps
        // its last good value.
        Some(AnimNode::Target(_)) if !value.is_finite(&anim.pool) => {
            if anim.nonfinite.insert((to, field.to_owned())) {
                log::warn!("dropped a non-finite value sent to {} of node {to}", field);
            }
        }
        Some(AnimNode::Target(t)) => {
            // 19775-1 4.4.2.2: an inputOutput field that receives an event sends its new value on as
            // `field_changed`, so ROUTEs can chain through Transforms, Materials, Switches… The
            // inputOnly fields (addChildren, removeChildren) and a CoordinateInterpolator's fraction
            // (which drives a morph rather than carrying the points) send nothing.
            let echo = !matches!(field, "addChildren" | "removeChildren")
                && !(matches!(t, Target::Coordinate(_)) && !matches!(value, Value::List(_)));
            if echo {
                queue.push_back((to, Cow::Owned(field.to_owned()), value));
            }
            writes.push((to, field.to_owned(), value));
        }
    }
}

/// One event arrives at node `to`: a Script hands it to the host (whose direct writes are delivered
/// too), anything else goes to [`deliver_plain`].
fn deliver(
    scene: &Scene,
    anim: &mut Animation,
    host: Option<&mut dyn ScriptHost>,
    (to, field, value): (u32, &str, Value),
    now: f64,
    queue: &mut Queue,
    writes: &mut Vec<(u32, String, Value)>,
) {
    if !matches!(anim.nodes.get(to as usize), Some(AnimNode::Behaviour(Behaviour::Script { .. }))) {
        deliver_plain(anim, (to, field, value), now, queue, writes);
        return;
    }
    let Some(h) = host else { return };
    let created_base = scene.created.len() + anim.created.len();
    let mut ctx = EventCtx::new(&mut anim.pool, scene, &anim.nodes, created_base);
    let out = h.event_with(to, field, value, now, &mut ctx);
    let direct = std::mem::take(&mut ctx.direct);
    let (created, structure) = (std::mem::take(&mut ctx.created), std::mem::take(&mut ctx.structure));
    anim.created.extend(created);
    anim.edits.extend(structure);
    for (o, v) in out {
        queue.push_back((to, Cow::Owned(o), v));
    }
    for (n, f, v) in direct {
        deliver_plain(anim, (n, &f, v), now, queue, writes);
    }
}

/// 19775-1 8.4.1: the fractional part of the cycles run `since_start` seconds after startTime,
/// except that a cycle boundary after the start gives 1, not 0.
fn cycle_fraction(since_start: f64, cycle: f64) -> f64 {
    match (since_start / cycle).fract() {
        0.0 if since_start > 0.0 => 1.0,
        f => f,
    }
}

/// Where a TimeSensor's cycles count from: its startTime, except that a startTime long before
/// load (`startTime='0'`, the default) counts from load, so a looping sensor starts its first
/// cycle with the scene instead of at an arbitrary phase of a run begun in 1970. A deliberate
/// departure from 19775-1 8.4.1 for those sensors only.
fn phase_origin(start: f64) -> f64 {
    if start < LOAD_TIME - 1.0e6 { LOAD_TIME - 1e-9 } else { start }
}

/// The events of a TimeSensor that becomes active at `now` because of an input (8.2.4.3).
fn activation(start: f64, cycle: f64, timing: &mut Timing, now: f64) -> Vec<(&'static str, Value)> {
    let cycle = cycle.max(1e-6);
    (timing.paused, timing.paused_for, timing.shift) = (false, 0.0, 0.0);
    let begun = phase_origin(start);
    let since_origin = now - begun;
    let n = (since_origin / cycle).floor() as i64;
    timing.cycle_n = n;
    timing.activated = now;
    vec![
        ("isActive", Value::Bool(true)),
        ("cycleTime", Value::Time(begun + n as f64 * cycle)),
        ("time", Value::Time(now)),
        ("fraction", Value::Float(cycle_fraction(since_origin, cycle) as f32)),
        ("elapsedTime", Value::Time(0.0)),
    ]
}

/// The events of a TimeSensor that an input stops at once (set_enabled FALSE, set_stopTime ≤ now).
fn deactivation(timing: &mut Timing) -> Vec<(&'static str, Value)> {
    let mut out = Vec::new();
    if std::mem::take(&mut timing.paused) {
        out.push(("isPaused", Value::Bool(false)));
    }
    out.push(("isActive", Value::Bool(false)));
    out
}

/// A behaviour receives one event and answers with zero or more events.
/// `v` as a list of the same kind as `like` (a metadata node's value): one value or a list of that kind,
/// a float list into a double one and back (a runner may type MFDouble as floats). `None` for anything else.
fn metadata_list(like: &List, v: Value, pool: &Pool) -> Option<List> {
    Some(match (like, v, pool.get(v)) {
        (List::Bool(_), _, Some(List::Bool(x))) => List::Bool(x.clone()),
        (List::Bool(_), Value::Bool(x), _) => List::Bool(vec![x]),
        (List::Int(_), _, Some(List::Int(x))) => List::Int(x.clone()),
        (List::Int(_), Value::Int(x), _) => List::Int(vec![x]),
        (List::Float(_), _, Some(List::Float(x))) => List::Float(x.clone()),
        (List::Float(_), _, Some(List::Time(x))) => List::Float(x.iter().map(|&d| d as f32).collect()),
        (List::Float(_), Value::Float(x), _) => List::Float(vec![x]),
        (List::Time(_), _, Some(List::Time(x))) => List::Time(x.clone()),
        (List::Time(_), _, Some(List::Float(x))) => List::Time(x.iter().map(|&f| f64::from(f)).collect()),
        (List::Time(_), Value::Time(x), _) => List::Time(vec![x]),
        (List::Time(_), Value::Float(x), _) => List::Time(vec![f64::from(x)]),
        (List::Str(_), _, Some(List::Str(x))) => List::Str(x.clone()),
        _ => return None,
    })
}

/// An MFDouble or MFFloat value as f64s.
fn f64_list(v: Value, pool: &Pool) -> Option<Vec<f64>> {
    match pool.get(v)? {
        List::Time(x) => Some(x.clone()),
        List::Float(x) => Some(x.iter().map(|&f| f64::from(f)).collect()),
        _ => None,
    }
}

fn receive(b: &mut Behaviour, field: &str, v: Value, now: f64, pool: &mut Pool) -> Vec<(&'static str, Value)> {
    match b {
        // 4.4.2.2: an inputOutput field stores the event and sends it on in the same timestamp.
        Behaviour::Physics { part, inputs } => {
            use crate::physics::{BODY_INPUTS, COLLECTION_INPUTS, Input, JOINT_INPUTS, Part};
            let known = match part {
                Part::Body { .. } => BODY_INPUTS,
                Part::Joint { .. } => JOINT_INPUTS,
                Part::Collection { .. } => COLLECTION_INPUTS,
            };
            let Some(&field) = known.iter().find(|f| **f == field) else { return Vec::new() };
            let input = match v {
                Value::Bool(b) => Input::Bool(b),
                Value::Float(f) => Input::Float(f),
                Value::Vec3(a) => Input::Vec3(a),
                Value::Rotation(q) => Input::Rotation(q),
                v => match pool.get(v) {
                    Some(List::Vec3(l)) => Input::Vec3s(l.clone()),
                    Some(List::Str(l)) => Input::Strings(l.clone()),
                    // An empty list arrives without its type.
                    Some(l) if l.is_empty() => Input::Vec3s(Vec::new()),
                    _ => return Vec::new(),
                },
            };
            inputs.push((field, input));
            vec![(field, v)]
        }
        Behaviour::CollisionSensor { .. }
        | Behaviour::MfFollower(_)
        | Behaviour::NavigationInfo
        | Behaviour::GeoLod { .. } => Vec::new(),
        Behaviour::Follower(f) => f.receive(field, v, now),
        // 19.3.1: a node with no keys sends nothing.
        Behaviour::Interpolator { key, .. } if field == "fraction" && key.is_empty() => Vec::new(),
        Behaviour::Interpolator { key, values } => match (field, v.float()) {
            ("fraction", Some(f)) => match values {
                KeyValues::Normals(rows) => rows_at(key, rows, f, slerp_normal)
                    .map(|r| ("value", pool.list(List::Vec3(r))))
                    .into_iter()
                    .collect(),
                KeyValues::Coords2D(rows) => {
                    rows_at(key, rows, f, Vec2::lerp).map(|r| ("value", pool.list(List::Vec2(r)))).into_iter().collect()
                }
                // CoordinateInterpolator (19.4.3): the MFVec3f row at f, which a Coordinate takes as its points.
                KeyValues::Coords(rows) => {
                    rows_at(key, rows, f, Vec3::lerp).map(|r| ("value", pool.list(List::Vec3(r)))).into_iter().collect()
                }
                _ => interpolate(key, values, f).map(|v| ("value", v)).into_iter().collect(),
            },
            // key and keyValue are inputOutput (19775-1 19.3.1): new tables take effect at once.
            ("key", _) => match pool.get(v) {
                Some(List::Float(k)) => {
                    *key = k.clone();
                    vec![("key", v)]
                }
                _ => Vec::new(),
            },
            ("keyValue", _) => match (values, pool.get(v)) {
                (KeyValues::Float(d), Some(List::Float(n))) => {
                    d.clone_from(n);
                    vec![("keyValue", v)]
                }
                (KeyValues::Vec2(d) | KeyValues::Coords2D(d), Some(List::Vec2(n))) => {
                    d.clone_from(n);
                    vec![("keyValue", v)]
                }
                (
                    KeyValues::Vec3(d) | KeyValues::Color(d) | KeyValues::Normals(d) | KeyValues::Coords(d),
                    Some(List::Vec3(n)),
                ) => {
                    d.clone_from(n);
                    vec![("keyValue", v)]
                }
                (KeyValues::Rotation(d), Some(List::Rotation(n))) => {
                    d.clone_from(n);
                    vec![("keyValue", v)]
                }
                (KeyValues::Int(d), Some(List::Int(n))) => {
                    d.clone_from(n);
                    vec![("keyValue", v)]
                }
                (KeyValues::Bool(d), Some(List::Bool(n))) => {
                    d.clone_from(n);
                    vec![("keyValue", v)]
                }
                _ => Vec::new(),
            },
            _ => Vec::new(),
        },
        Behaviour::Spline(sp) if matches!(field, "key" | "keyValue" | "keyVelocity") => {
            let v4 = |l: &List| -> Option<Vec<glam::Vec4>> {
                Some(match l {
                    List::Float(x) => x.iter().map(|&a| glam::Vec4::new(a, 0.0, 0.0, 0.0)).collect(),
                    List::Vec2(x) => x.iter().map(|a| a.extend(0.0).extend(0.0)).collect(),
                    List::Vec3(x) => x.iter().map(|a| a.extend(0.0)).collect(),
                    _ => return None,
                })
            };
            let taken = match (field, pool.get(v)) {
                ("key", Some(List::Float(k))) => sp.edit("key", Some(k.clone()), None),
                (f, Some(l)) => match v4(l) {
                    Some(x) => sp.edit(f, None, Some(x)),
                    None => false,
                },
                _ => false,
            };
            let name = match field {
                "key" => "key",
                "keyValue" => "keyValue",
                _ => "keyVelocity",
            };
            if taken { vec![(name, v)] } else { Vec::new() }
        }
        // closed and normalizeVelocity are inputOutput too (19.4.x): rebuild with the new flag.
        Behaviour::Spline(sp) if matches!(field, "closed" | "normalizeVelocity") => match v {
            Value::Bool(b) => {
                sp.set_flag(field, b);
                vec![(if field == "closed" { "closed" } else { "normalizeVelocity" }, v)]
            }
            _ => Vec::new(),
        },
        Behaviour::Spline(sp) if field == "fraction" && sp.is_empty() => Vec::new(),
        Behaviour::Spline(sp) => match (field, v.float()) {
            ("fraction", Some(f)) => sp
                .at(f)
                .map(|x| {
                    let out = match sp.dims {
                        1 => Value::Float(x.x),
                        2 => Value::Vec2(x.truncate().truncate()),
                        _ => Value::Vec3(x.truncate()),
                    };
                    ("value", out)
                })
                .into_iter()
                .collect(),
            _ => Vec::new(),
        },
        Behaviour::Squad(sq) => match (field, v.float()) {
            ("fraction", Some(f)) => sq.at(f).map(|q| ("value", Value::Rotation(q))).into_iter().collect(),
            _ => Vec::new(),
        },
        Behaviour::GeoInterpolator(g) => match (field, v.float()) {
            ("fraction", Some(f)) => match g.at(f) {
                Some((geo, local)) => vec![("geovalue", Value::Vec3d(geo)), ("value", Value::Vec3(local))],
                None => Vec::new(),
            },
            _ => Vec::new(),
        },
        Behaviour::NurbsCurve { eval, orientation } => match field {
            "fraction" => {
                let Some(f) = v.float() else { return Vec::new() };
                let out = if *orientation {
                    eval.tangent(f64::from(f)).map(|t| Value::Rotation(Quat::from_rotation_arc(Vec3::Z, t.as_vec3())))
                } else {
                    eval.point(f64::from(f)).map(|c| Value::Vec3(c.as_vec3()))
                };
                out.map(|x| ("value", x)).into_iter().collect()
            }
            // inputOutput fields (4.4.2.2): stored, used from the next fraction on.
            "knot" => f64_list(v, pool).map(|k| eval.knot = k).into_iter().map(|_| ("knot", v)).collect(),
            "weight" => f64_list(v, pool).map(|w| eval.weight = w).into_iter().map(|_| ("weight", v)).collect(),
            "order" => v.int().map(|o| eval.order = o).into_iter().map(|_| ("order", v)).collect(),
            "controlPoint" => match pool.get(v) {
                Some(List::Vec3(p)) => {
                    eval.points = p.iter().map(|q| q.as_dvec3()).collect();
                    Vec::new()
                }
                _ => Vec::new(),
            },
            _ => Vec::new(),
        },
        Behaviour::NurbsSurface(s) => match field {
            "fraction" => {
                let Some((p, n)) = v.vec2().and_then(|uv| s.at(uv)) else { return Vec::new() };
                let mut out = vec![("position", Value::Vec3(p.as_vec3()))];
                out.extend(n.map(|n| ("normal", Value::Vec3(n.as_vec3()))));
                out
            }
            "weight" => f64_list(v, pool).map(|w| s.weight = w).into_iter().map(|_| ("weight", v)).collect(),
            "controlPoint" => {
                if let Some(List::Vec3(p)) = pool.get(v) {
                    s.points = p.iter().map(|q| q.as_dvec3()).collect();
                }
                Vec::new()
            }
            _ => Vec::new(),
        },
        Behaviour::Ease { key, ease } => match (field, v.float()) {
            ("fraction", Some(f)) => vec![("modifiedFraction", Value::Float(crate::interp::ease(key, ease, f)))],
            // key and easeInEaseOut are inputOutput (19.4.4): new tables take effect at once.
            ("key", _) => match pool.get(v) {
                Some(List::Float(k)) => {
                    *key = k.clone();
                    vec![("key", v)]
                }
                _ => Vec::new(),
            },
            ("easeInEaseOut", _) => match pool.get(v) {
                Some(List::Vec2(e)) => {
                    *ease = e.clone();
                    vec![("easeInEaseOut", v)]
                }
                _ => Vec::new(),
            },
            _ => Vec::new(),
        },
        Behaviour::Sequencer { key, values, at } => {
            let n = key.len();
            let value = |values: &KeyValues, i: usize| match values {
                KeyValues::Int(x) => x.get(i).map(|&x| Value::Int(x)),
                KeyValues::Bool(x) => x.get(i).map(|&x| Value::Bool(x)),
                _ => None,
            };
            let len = match values {
                KeyValues::Int(x) => x.len(),
                KeyValues::Bool(x) => x.len(),
                _ => 0,
            };
            match (field, pool.get(v)) {
                ("key", Some(List::Float(k))) => {
                    *key = k.clone();
                    *at = None;
                    return vec![("key", v)];
                }
                ("keyValue", Some(l)) => {
                    match (values, l) {
                        (KeyValues::Int(d), List::Int(x)) => d.clone_from(x),
                        (KeyValues::Bool(d), List::Bool(x)) => d.clone_from(x),
                        _ => return Vec::new(),
                    }
                    *at = None;
                    return vec![("keyValue", v)];
                }
                _ => {}
            }
            // 30.2.4: no keys, or key and keyValue of different lengths: the result is undefined.
            if n == 0 || len != n {
                return Vec::new();
            }
            let pick = match (field, v.float(), v.boolean()) {
                // 30.2.4: [key[i], key[i+1]) selects keyValue[i]; a key given more than once
                // selects its first value; below the first key the first value, past the last the last.
                ("fraction", Some(f), _) => {
                    if f < key[0] {
                        0
                    } else if let Some(i) = key.iter().position(|&k| k == f) {
                        i
                    } else {
                        key.partition_point(|&k| k < f) - 1
                    }
                }
                // 30.3.1: next and previous step through the key values, wrapping; FALSE does nothing.
                ("next", _, Some(true)) => (at.unwrap_or(0) + 1) % n,
                ("previous", _, Some(true)) => (at.unwrap_or(0) + n - 1) % n,
                _ => return Vec::new(),
            };
            // One value_changed per key interval: a fraction that selects the same value again is quiet.
            if field == "fraction" && *at == Some(pick) {
                return Vec::new();
            }
            *at = Some(pick);
            value(values, pick).map(|x| ("value", x)).into_iter().collect()
        }
        Behaviour::BooleanFilter => match (field, v.boolean()) {
            ("boolean", Some(x)) => {
                let mut out = vec![("inputNegate", Value::Bool(!x))];
                out.push(if x { ("inputTrue", Value::Bool(true)) } else { ("inputFalse", Value::Bool(false)) });
                out
            }
            _ => Vec::new(),
        },
        Behaviour::BooleanToggle { state } => match (field, v.boolean()) {
            ("boolean", Some(true)) => {
                *state = !*state;
                vec![("toggle", Value::Bool(*state))]
            }
            // toggle is inputOutput: set_toggle sets the state (and sends it on).
            ("toggle", Some(x)) => {
                *state = x;
                vec![("toggle", Value::Bool(x))]
            }
            _ => Vec::new(),
        },
        Behaviour::Metadata(l) => match (field, metadata_list(l, v, pool)) {
            ("value", Some(new)) => {
                **l = new;
                vec![("value", pool.list((**l).clone()))]
            }
            _ => Vec::new(),
        },
        Behaviour::Inline { load, requests, .. } => match field {
            // load and url are inputOutput: stored and echoed now, acted on after the cascade (9.4.2).
            "load" => match v.boolean() {
                Some(b) => {
                    *load = b;
                    requests.push(crate::inline::Request::Load(b));
                    vec![("load", v)]
                }
                None => Vec::new(),
            },
            "url" => match pool.get(v) {
                Some(List::Str(urls)) => {
                    requests.push(crate::inline::Request::Url(urls.clone()));
                    vec![("url", v)]
                }
                _ => match pool.text(v) {
                    Some(t) => {
                        requests.push(crate::inline::Request::Url(vec![t.to_owned()]));
                        vec![("url", v)]
                    }
                    None => Vec::new(),
                },
            },
            _ => Vec::new(),
        },
        Behaviour::LoadSensor { enabled, .. } => {
            if let ("enabled", Some(b)) = (field, v.boolean()) {
                *enabled = b;
            }
            Vec::new()
        }
        Behaviour::Viewpoint { .. } | Behaviour::Script { .. } | Behaviour::Import { .. } | Behaviour::Unloaded => {
            Vec::new()
        }
        Behaviour::Drag(d) => {
            d.receive(field, v);
            Vec::new()
        }
        Behaviour::Env(e) => e.receive(field, v, now),
        Behaviour::Pick(p) => p.receive(field, v),
        Behaviour::Key(k) => {
            if let ("enabled", Some(x)) = (field, v.boolean()) {
                k.enabled = x;
            }
            Vec::new()
        }
        Behaviour::Strings(s) => {
            match (field, v.boolean()) {
                ("enabled", Some(x)) => {
                    s.enabled = x;
                    if !x && std::mem::take(&mut s.active) {
                        s.text.clear();
                        return vec![("isActive", Value::Bool(false))];
                    }
                }
                ("deletionAllowed", Some(x)) => s.deletion_allowed = x,
                _ => {}
            }
            Vec::new()
        }
        Behaviour::TouchSensor { enabled, over, active, .. } => {
            if let ("enabled", Some(x)) = (field, v.boolean()) {
                *enabled = x;
                if !x {
                    (*over, *active) = (false, false);
                }
            }
            Vec::new()
        }
        Behaviour::TimeTrigger => match (field, v.boolean()) {
            ("boolean", Some(_)) => vec![("triggerTime", Value::Time(now))],
            _ => Vec::new(),
        },
        Behaviour::BooleanTrigger => match (field, v.time()) {
            ("triggerTime", Some(_)) => vec![("triggerTrue", Value::Bool(true))],
            _ => Vec::new(),
        },
        // 30.4.6: a TRUE set_boolean sends triggerValue; setting integerKey sends it too.
        Behaviour::IntegerTrigger { key } => match (field, v.boolean()) {
            ("boolean", Some(true)) => vec![("triggerValue", Value::Int(*key))],
            ("integerKey", _) => match v.int() {
                Some(k) => {
                    *key = k;
                    vec![("integerKey", Value::Int(k)), ("triggerValue", Value::Int(k))]
                }
                None => Vec::new(),
            },
            _ => Vec::new(),
        },
        Behaviour::TimeSensor { start, stop, enabled, cycle, looping, active, timing, finished } => {
            // 19775-1 8.4.1: an active TimeSensor ignores set_startTime, and a set_stopTime at or
            // before its startTime. A new cycleInterval changes its speed and keeps its place.
            // A field that takes the event sends it on as its `_changed` (4.4.2.2).
            // 8.2.3: what time alone causes in this timestamp came first (the clocks tick before
            // events flow); an input then takes effect at once, in the same timestamp.
            let ended = |start: f64, stop: f64, looping: bool, cycle: f64| {
                (stop > start && now >= stop) || (!looping && now >= start + cycle)
            };
            match field {
                "startTime" if !*active => {
                    let Some(t) = v.time() else { return Vec::new() };
                    *start = t;
                    *finished = f64::NAN;
                    let mut out = vec![("startTime", v)];
                    if *enabled && now >= t && !ended(t, *stop, *looping, *cycle) {
                        *active = true;
                        out.extend(activation(t, *cycle, timing, now));
                    }
                    out
                }
                "stopTime" => {
                    let Some(t) = v.time().filter(|&t| !*active || t > *start) else { return Vec::new() };
                    *stop = t;
                    let mut out = vec![("stopTime", v)];
                    if *active && t <= now {
                        out.extend(deactivation(timing));
                        *active = false;
                        *finished = *start;
                    }
                    out
                }
                // 8.2.4.4: a pauseTime or resumeTime input that makes the sensor due to pause or
                // resume takes effect now.
                "pauseTime" | "resumeTime" => {
                    let Some(t) = v.time() else { return Vec::new() };
                    let mut out = if field == "pauseTime" {
                        timing.pause = t;
                        vec![("pauseTime", v)]
                    } else {
                        timing.resume = t;
                        vec![("resumeTime", v)]
                    };
                    if !*active {
                        return out;
                    }
                    // The field sends once in this timestamp (4.4.8.3): the report of the moment.
                    if !timing.paused && now >= timing.pause && timing.pause > timing.resume {
                        (timing.paused, timing.paused_since, timing.pause) = (true, now, now);
                        out.retain(|(f, _)| *f != "pauseTime");
                        out.push(("isPaused", Value::Bool(true)));
                        out.push(("pauseTime", Value::Time(now)));
                    } else if timing.paused && now >= timing.resume && timing.resume > timing.pause {
                        timing.paused = false;
                        timing.paused_for += (now - timing.paused_since).max(0.0);
                        timing.resume = now;
                        let run = now - phase_origin(*start) - timing.shift - timing.paused_for;
                        out.retain(|(f, _)| *f != "resumeTime");
                        out.push(("isPaused", Value::Bool(false)));
                        out.push(("resumeTime", Value::Time(now)));
                        out.push(("time", Value::Time(now)));
                        out.push(("fraction", Value::Float(cycle_fraction(run, cycle.max(1e-6)) as f32)));
                        out.push(("elapsedTime", Value::Time(now - timing.activated - timing.paused_for)));
                    }
                    out
                }
                "enabled" => {
                    let Some(x) = v.boolean() else { return Vec::new() };
                    let was = std::mem::replace(enabled, x);
                    let mut out = vec![("enabled", v)];
                    if !x && *active {
                        out.extend(deactivation(timing));
                        *active = false;
                    } else if x && !was && !*active && now >= *start && !ended(*start, *stop, *looping, *cycle) {
                        *active = true;
                        out.extend(activation(*start, *cycle, timing, now));
                    }
                    out
                }
                "cycleInterval" => {
                    let Some(t) = v.time().filter(|&t| t > 0.0) else { return Vec::new() };
                    if *active {
                        let run = now - phase_origin(*start) - timing.shift - timing.paused_total(now);
                        let cycles = run / cycle.max(1e-6);
                        timing.shift += run - cycles * t;
                        timing.cycle_n = cycles.floor() as i64;
                    }
                    *cycle = t;
                    vec![("cycleInterval", v)]
                }
                "loop" => v.boolean().map(|x| *looping = x).map(|()| ("loop", v)).into_iter().collect(),
                _ => Vec::new(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_names_normalise() {
        assert_eq!(field_name("set_fraction"), "fraction");
        assert_eq!(field_name("value_changed"), "value");
        assert_eq!(field_name("elapsedTime"), "elapsedTime");
    }

    #[test]
    fn bracket_and_step() {
        let key = [0.0, 0.5, 1.0];
        assert_eq!(bracket(&key, 0.25), (0, 1, 0.5));
        assert_eq!(bracket(&key, 2.0), (2, 2, 0.0));
        assert_eq!(step(&key, 0.6), 1);
    }

    #[test]
    fn colour_interpolation_goes_through_hsv() {
        // Red → blue through HSV passes magenta, not the dark purple of RGB.
        let mid = lerp_color(Vec3::X, Vec3::Z, 0.5);
        assert!((mid - Vec3::new(1.0, 0.0, 1.0)).length() < 1e-5, "{mid}");
        assert!((lerp_color(Vec3::X, Vec3::Z, 0.0) - Vec3::X).length() < 1e-6);
    }

    #[test]
    fn a_hueless_end_takes_the_other_ends_hue() {
        // White → blue stays between them (no detour through red / magenta).
        let mid = lerp_color(Vec3::ONE, Vec3::new(0.1, 0.3, 0.9), 0.5);
        assert!(mid.z >= mid.y && mid.y >= mid.x, "{mid}");
        // Black → green brightens green; it does not pass through red.
        let mid = lerp_color(Vec3::ZERO, Vec3::new(0.1, 1.0, 0.2), 0.5);
        assert!(mid.y > mid.x && mid.y > mid.z, "{mid}");
        assert!((lerp_color(Vec3::splat(0.5), Vec3::X, 1.0) - Vec3::X).length() < 1e-6);
    }

    #[test]
    fn hsv_round_trip() {
        for c in [Vec3::new(0.2, 0.5, 0.9), Vec3::new(0.9, 0.1, 0.1), Vec3::splat(0.4)] {
            assert!((hsv_to_rgb(rgb_to_hsv(c)) - c).length() < 1e-5);
        }
    }
}
