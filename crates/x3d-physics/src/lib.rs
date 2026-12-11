//! X3D 4 Rigid Body Physics for x3d.wgpu, simulated by [Rapier](https://rapier.rs).
//!
//! `x3d-scene` reads each `RigidBodyCollection` into data (`Scene::physics`) and draws every body's
//! collidables under a transform node the body owns. [`Physics`] builds a Rapier world from that
//! data and, on each [`Physics::step_to`], advances it in fixed 1/60 s steps, writes each body's
//! pose into its node, and sends `position_changed`, `orientation_changed`, `linearVelocity_changed`
//! and `angularVelocity_changed` along any ROUTE that reads the body. The same time always gives
//! the same state, so `render --time 3` is reproducible.
//!
//! A collection's `collider` (CollisionCollection) picks which collidables touch and sets their
//! bounce and friction; a CollisionSensor watching it gets each step's contacts ([`Physics::contacts`])
//! and sends `isActive` when they start and stop. A MotorJoint with `autoCalc` turns its bodies with
//! its torques; without, position motors hold the bodies at its angles.
//!
//! ```no_run
//! let mut scene = x3d_scene::load("scenes/11_physics.x3d")?;
//! let mut physics = x3d_physics::Physics::new(&scene);
//! physics.step_to(&mut scene, 2.0); // two seconds of falling
//! # Ok::<(), x3d_scene::Error>(())
//! ```

use glam::{Quat, Vec3};
use rapier3d::prelude::*;
use x3d_scene::Scene;
use x3d_scene::physics::{ColliderShape, Contact, JointKind};
use x3d_scene::runtime::{Local, Trs, Value};

/// Simulation step, seconds.
pub const DT: f64 = 1.0 / 60.0;
/// The most steps one call runs (ten seconds), so a stalled tab does not freeze on return.
pub const MAX_STEPS_PER_CALL: u32 = 600;
/// The most contacts a collection reports per step.
pub const MAX_CONTACTS: usize = 256;
/// MotorJoint position motors (Rapier's acceleration-based model, so independent of mass): about
/// critically damped, settling in a quarter second.
/// How far apart two collidables may be and still touch (metres).
const TOUCHING: f32 = 0.01;
const MOTOR_STIFFNESS: f32 = 200.0;
const MOTOR_DAMPING: f32 = 30.0;

fn v(a: Vec3) -> rapier3d::math::Vector {
    rapier3d::math::Vector::from_array(a.to_array())
}
fn q(a: Quat) -> rapier3d::math::Rotation {
    rapier3d::math::Rotation::from_array(a.to_array())
}

struct World {
    enabled: bool,
    gravity: rapier3d::math::Vector,
    params: IntegrationParameters,
    pipeline: PhysicsPipeline,
    islands: IslandManager,
    broad: DefaultBroadPhase,
    narrow: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    joints: ImpulseJointSet,
    multibody: MultibodyJointSet,
    soft: SoftBodySet,
    ccd: CCDSolver,
    /// Per X3D body: its Rapier handle, transform node and event-graph node.
    handles: Vec<(RigidBodyHandle, u32, Option<u32>)>,
    /// A CollisionSensor watches it: gather `contacts` after each step.
    watched: bool,
    contacts: Vec<Contact>,
}

/// A CollisionSensor's state between steps.
#[derive(Debug, Clone)]
struct Sensor {
    world: Option<usize>,
    enabled: bool,
    anim: Option<u32>,
    active: bool,
}

/// The Rapier worlds of one scene, one per RigidBodyCollection.
pub struct Physics {
    worlds: Vec<World>,
    sensors: Vec<Sensor>,
    /// Simulated time, seconds since load.
    pub time: f64,
    /// Steps run so far.
    pub steps: u64,
}

impl std::fmt::Debug for Physics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Physics")
            .field("collections", &self.worlds.len())
            .field("bodies", &self.body_count())
            .field("time", &self.time)
            .finish()
    }
}

impl Physics {
    /// Build the worlds from the scene's RigidBodyCollections (as loaded: call it before stepping).
    pub fn new(scene: &Scene) -> Self {
        let sensors: Vec<Sensor> = scene
            .collision_sensors
            .iter()
            .map(|s| Sensor {
                world: s.collection.map(|c| c as usize),
                enabled: s.enabled,
                anim: s.anim,
                active: false,
            })
            .collect();
        let mut worlds: Vec<World> = scene.physics.iter().map(World::new).collect();
        for s in sensors.iter().filter(|s| s.enabled) {
            if let Some(w) = s.world.and_then(|w| worlds.get_mut(w)) {
                w.watched = true;
            }
        }
        Self { worlds, sensors, time: 0.0, steps: 0 }
    }

    /// True when the scene has no rigid bodies (nothing to do each frame).
    pub fn is_empty(&self) -> bool {
        self.body_count() == 0
    }

    pub fn body_count(&self) -> usize {
        self.worlds.iter().map(|w| w.handles.len()).sum()
    }

    /// Advance to `t` seconds after load in fixed steps, then write every body's pose into the
    /// scene and send its events. Returns true when anything moved. Going back in time rebuilds
    /// the worlds from the scene's initial data and runs forward again.
    pub fn step_to(&mut self, scene: &mut Scene, t: f64) -> bool {
        if t + 1e-9 < self.time {
            *self = Self::new(scene);
        }
        let mut n = 0;
        while self.time + DT <= t + 1e-9 && n < MAX_STEPS_PER_CALL {
            for w in &mut self.worlds {
                w.step();
            }
            self.time += DT;
            self.steps += 1;
            n += 1;
        }
        if n == 0 {
            return false;
        }
        if n == MAX_STEPS_PER_CALL {
            self.time = self.time.max(t); // drop the backlog rather than fall further behind
        }
        self.write_back(scene);
        true
    }

    /// CollisionSensor `sensor`'s contacts after the last step (empty when it is disabled or its
    /// collider belongs to no collection): 19775-1 37.4.4's Contact fields, in the collection's frame.
    pub fn contacts(&self, sensor: usize) -> &[Contact] {
        self.sensors
            .get(sensor)
            .filter(|s| s.enabled)
            .and_then(|s| self.worlds.get(s.world?))
            .map_or(&[], |w| &w.contacts)
    }

    /// Whether CollisionSensor `sensor` saw contacts at the last step (its `isActive`).
    pub fn sensor_active(&self, sensor: usize) -> bool {
        self.sensors.get(sensor).is_some_and(|s| s.active)
    }

    fn write_back(&mut self, scene: &mut Scene) {
        let mut events = Vec::new();
        for w in &self.worlds {
            for &(h, node, anim) in &w.handles {
                let b = &w.bodies[h];
                let p = Vec3::from_array(b.translation().to_array());
                let r = Quat::from_array(b.rotation().to_array());
                if let Some(n) = scene.nodes.get_mut(node as usize) {
                    n.local = Local::Trs(Trs { translation: p, rotation: r, ..Trs::default() });
                }
                if let Some(a) = anim {
                    let lin = Vec3::from_array(b.linvel().to_array());
                    let ang = Vec3::from_array(b.angvel().to_array());
                    events.push((a, p, r, lin, ang));
                }
            }
        }
        scene.update_worlds();
        scene.update_light_worlds();
        // CollisionSensors: `isActive` when contacts start and stop.
        let mut sensor_events = Vec::new();
        for s in &mut self.sensors {
            let active = s.enabled && s.world.and_then(|w| self.worlds.get(w)).is_some_and(|w| !w.contacts.is_empty());
            if active != s.active {
                s.active = active;
                if let Some(a) = s.anim {
                    sensor_events.push((a, active));
                }
            }
        }
        for (a, active) in sensor_events {
            scene.emit(a, &[("isActive", Value::Bool(active))], self.time);
        }
        for (a, p, r, lin, ang) in events {
            scene.emit(
                a,
                &[
                    ("position_changed", Value::Vec3(p)),
                    ("orientation_changed", Value::Rotation(r)),
                    ("linearVelocity_changed", Value::Vec3(lin)),
                    ("angularVelocity_changed", Value::Vec3(ang)),
                ],
                self.time,
            );
        }
    }

    /// Position of the body `DEF`ed `def`, in its collection's frame (for tests and tools).
    pub fn body_position(&self, scene: &Scene, def: &str) -> Option<Vec3> {
        for (c, w) in scene.physics.iter().zip(&self.worlds) {
            if let Some(i) = c.bodies.iter().position(|b| b.def.as_deref() == Some(def)) {
                let b = &w.bodies[w.handles[i].0];
                return Some(Vec3::from_array(b.translation().to_array()));
            }
        }
        None
    }
}

impl World {
    fn new(c: &x3d_scene::physics::BodyCollection) -> Self {
        let mut params = IntegrationParameters { dt: DT as f32, ..IntegrationParameters::default() };
        params.num_solver_iterations = (c.iterations as usize).clamp(1, 64);
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut handles = Vec::new();
        // The collider: who touches whom, with what bounce and friction (without one: everyone, the defaults).
        let filter = c.collider.as_ref();
        let friction = filter.and_then(|f| f.friction).unwrap_or(0.6);
        let restitution = filter.map_or(0.2, |f| f.bounce);
        let touches = |col: &x3d_scene::physics::Collider| {
            filter.is_none_or(|f| f.enabled && col.collidable.iter().any(|id| f.members.contains(id)))
        };
        for (bi, b) in c.bodies.iter().enumerate() {
            let builder = if b.fixed { RigidBodyBuilder::fixed() } else { RigidBodyBuilder::dynamic() };
            let rb = builder
                .pose(rapier3d::math::Pose::from_parts(v(b.position), q(b.orientation)))
                .linvel(v(b.linear_velocity))
                .angvel(v(b.angular_velocity))
                .linear_damping(b.linear_damping)
                .angular_damping(b.angular_damping)
                .enabled(b.enabled)
                .build();
            let h = bodies.insert(rb);
            let share = b.mass / b.colliders.len().max(1) as f32;
            for col in &b.colliders {
                let shape = match col.shape {
                    ColliderShape::Box { size } => ColliderBuilder::cuboid(size.x * 0.5, size.y * 0.5, size.z * 0.5),
                    ColliderShape::Sphere { radius } => ColliderBuilder::ball(radius),
                    ColliderShape::Cylinder { radius, height } => ColliderBuilder::cylinder(height * 0.5, radius),
                    ColliderShape::Cone { radius, height } => ColliderBuilder::cone(height * 0.5, radius),
                };
                let groups = if touches(col) { InteractionGroups::all() } else { InteractionGroups::none() };
                let collider = shape
                    .position(rapier3d::math::Pose::from_parts(v(col.translation), q(col.rotation)))
                    .mass(share)
                    .friction(friction)
                    .restitution(restitution)
                    .collision_groups(groups)
                    .user_data(((bi as u128) << 32) | u128::from(col.collidable[0]))
                    .build();
                colliders.insert_with_parent(collider, h, &mut bodies);
            }
            handles.push((h, b.node, b.anim));
        }
        let mut joints = ImpulseJointSet::new();
        let mut world_anchor = None;
        for j in &c.joints {
            let mut end = |i: Option<usize>| match i {
                Some(i) => handles[i].0,
                None => *world_anchor.get_or_insert_with(|| bodies.insert(RigidBodyBuilder::fixed().build())),
            };
            let (b1, b2) = (end(j.body1), end(j.body2));
            // Anchors: the joint's anchorPoint in each body's own frame.
            let local = |h: RigidBodyHandle| bodies[h].position().inverse() * v(j.anchor);
            let (a1, a2) = (local(b1), local(b2));
            let data: GenericJoint = match j.kind {
                // Torques: turn body2 one way and body1 the other, every step (Rapier keeps user torques).
                JointKind::Motor { axes, auto_calc: true } => {
                    for a in axes.iter().flatten() {
                        let t = a.axis * a.torque;
                        bodies[b2].add_torque(v(t), true);
                        bodies[b1].add_torque(v(-t), true);
                    }
                    continue;
                }
                // Angles: a joint that holds nothing in place, with a position motor per axis in a
                // frame whose X, Y and Z are the motor axes (made square when they are not).
                JointKind::Motor { axes, auto_calc: false } => {
                    let first = axes.iter().flatten().next().map_or(Vec3::X, |a| a.axis);
                    let second = axes[1].map_or_else(|| first.any_orthonormal_vector(), |a| a.axis);
                    let x = first.normalize_or(Vec3::X);
                    let y = (second - x * second.dot(x)).normalize_or(x.any_orthonormal_vector());
                    let basis = Quat::from_mat3(&glam::Mat3::from_cols(x, y, x.cross(y)));
                    let frame = |h: RigidBodyHandle, anchor| {
                        let r = Quat::from_array(bodies[h].rotation().to_array());
                        rapier3d::math::Pose::from_parts(anchor, q(r.inverse() * basis))
                    };
                    let mut jb = GenericJointBuilder::new(JointAxesMask::empty())
                        .local_frame1(frame(b1, a1))
                        .local_frame2(frame(b2, a2));
                    for (axis, m) in [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ].into_iter().zip(axes) {
                        if let Some(m) = m {
                            jb = jb.motor_position(axis, m.angle, MOTOR_STIFFNESS, MOTOR_DAMPING);
                        }
                    }
                    jb.build()
                }
                JointKind::Ball | JointKind::TwoAxis { .. } => {
                    SphericalJointBuilder::new().local_anchor1(a1).local_anchor2(a2).into()
                }
                JointKind::Hinge { axis, min, max } => {
                    let mut jb = RevoluteJointBuilder::new(v(axis)).local_anchor1(a1).local_anchor2(a2);
                    if min <= max && (max - min) < std::f32::consts::TAU - 1e-3 {
                        jb = jb.limits([min, max]);
                    }
                    jb.into()
                }
                JointKind::Slider { axis, min, max } => {
                    let mut jb = PrismaticJointBuilder::new(v(axis)).local_anchor1(a1).local_anchor2(a2);
                    if min <= max {
                        jb = jb.limits([min, max]);
                    }
                    jb.into()
                }
            };
            joints.insert(b1, b2, data, true);
        }
        Self {
            enabled: c.enabled,
            gravity: v(c.gravity),
            params,
            pipeline: PhysicsPipeline::new(),
            islands: IslandManager::new(),
            broad: DefaultBroadPhase::default(),
            narrow: NarrowPhase::new(),
            bodies,
            colliders,
            joints,
            multibody: MultibodyJointSet::new(),
            soft: SoftBodySet::new(),
            ccd: CCDSolver::new(),
            handles,
            watched: false,
            contacts: Vec::new(),
        }
    }

    /// The touching points of this step, for the CollisionSensors (at most [`MAX_CONTACTS`]).
    fn gather_contacts(&mut self) {
        self.contacts.clear();
        let unpack = |c: &Collider| ((c.user_data >> 32) as usize, c.user_data as u32);
        for pair in self.narrow.contact_pairs() {
            if !pair.has_any_active_contact() {
                continue;
            }
            let (Some(c1), Some(c2)) = (self.colliders.get(pair.collider1), self.colliders.get(pair.collider2)) else {
                continue;
            };
            let ((body1, geometry1), (body2, geometry2)) = (unpack(c1), unpack(c2));
            for m in pair.manifolds() {
                // Resting contacts float a hair apart (Rapier's prediction distance): within a centimetre counts.
                for p in m.points.iter().filter(|p| p.dist <= TOUCHING) {
                    if self.contacts.len() >= MAX_CONTACTS {
                        return;
                    }
                    let at = *c1.position() * p.local_p1;
                    self.contacts.push(Contact {
                        position: Vec3::from_array(at.to_array()),
                        normal: Vec3::from_array(m.data.normal.to_array()),
                        depth: (-p.dist).max(0.0),
                        body1,
                        body2,
                        geometry1,
                        geometry2,
                        bounce: c1.restitution().max(c2.restitution()),
                        friction: (c1.friction() * c2.friction()).sqrt(),
                    });
                }
            }
        }
    }

    fn step(&mut self) {
        if !self.enabled {
            return;
        }
        self.pipeline.step(
            self.gravity,
            &self.params,
            &mut self.islands,
            &mut self.broad,
            &mut self.narrow,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.joints,
            &mut self.multibody,
            &mut self.soft,
            &mut self.ccd,
            &(),
            &(),
        );
        if self.watched {
            self.gather_contacts();
        }
    }
}
