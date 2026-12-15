use std::{
    collections::BTreeMap,
    f32::consts::{FRAC_PI_2, TAU},
};

use glam::{Mat3, Mat4, Quat, Vec3};
use x3d_scene::{
    LoadOptions, Scene,
    runtime::{AnimNode, Local, Target, Trs},
};

use crate::{
    assets::AssetResolver,
    error::{BridgeError, Result},
    joint_state::JointStateAdapter,
    kinematics::{JointLimitPolicy, joint_motion},
    model::{Geometry, Joint, JointKind, Pose, RobotModel, Transform3, UrdfMaterial, Visual},
};

/// Convert the usual URDF Z-up convention to X3D's Y-up world frame, or leave a
/// source model unchanged when its coordinates are already authored for X3D.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CoordinateFrame {
    #[default]
    UrdfZUpToX3dYUp,
    Identity,
}

impl CoordinateFrame {
    fn rotation(self) -> Quat {
        match self {
            Self::UrdfZUpToX3dYUp => Quat::from_rotation_x(-FRAC_PI_2),
            Self::Identity => Quat::IDENTITY,
        }
    }

    pub fn matrix(self) -> Mat4 {
        Mat4::from_quat(self.rotation())
    }
}

/// Whether mesh and texture references stay as URLs or are embedded as X3D data URLs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AssetMode {
    /// Keep the URDF URI verbatim. Paths are interpreted relative to the exported X3D file.
    #[default]
    Reference,
    /// Read through an [`AssetResolver`] and embed the bytes. The X3D becomes self-contained.
    InlineData,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CameraMode {
    #[default]
    AutoFrame,
    Fixed,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceStyle {
    pub base_color: Vec3,
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: Vec3,
}

impl Default for SurfaceStyle {
    fn default() -> Self {
        Self { base_color: Vec3::new(0.38, 0.46, 0.55), metallic: 0.62, roughness: 0.34, emissive: Vec3::ZERO }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StudioLight {
    pub direction: Vec3,
    pub color: Vec3,
    pub intensity: f32,
    pub ambient_intensity: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RobotStyle {
    pub default_material: SurfaceStyle,
    /// Named source materials can be upgraded to specific PBR looks without changing the URDF.
    pub material_overrides: BTreeMap<String, SurfaceStyle>,
    /// Used for unmaterialed links (and named materials without color), selected by a stable name hash.
    pub palette: Vec<Vec3>,
    pub use_urdf_colors: bool,
    pub show_joint_axes: bool,
    pub show_link_frames: bool,
    pub helper_length: f32,
    pub joint_axis_color: Vec3,
    pub frame_axis_colors: [Vec3; 3],
    pub show_ground: bool,
    pub show_grid: bool,
    /// Zero means derive the stage size from model bounds.
    pub ground_extent: f32,
    pub grid_spacing: f32,
    pub ground_color: Vec3,
    pub grid_color: Vec3,
    pub grid_axis_color: Vec3,
    pub background_top: Vec3,
    pub background_horizon: Vec3,
    pub key_light: StudioLight,
    pub fill_light: StudioLight,
    pub camera_mode: CameraMode,
    pub camera_position: Vec3,
    pub camera_target: Vec3,
    pub field_of_view: f32,
}

impl RobotStyle {
    /// Dark, high-contrast studio look: preserved URDF albedo, calibrated PBR defaults,
    /// restrained floor grid, soft teal fill and small amber joint-axis glyphs.
    pub fn studio() -> Self {
        Self {
            default_material: SurfaceStyle::default(),
            material_overrides: BTreeMap::new(),
            palette: vec![
                Vec3::new(0.68, 0.75, 0.82),  // ceramic titanium
                Vec3::new(0.10, 0.19, 0.25),  // blue graphite
                Vec3::new(0.035, 0.58, 0.57), // anodized teal
                Vec3::new(0.88, 0.31, 0.13),  // signal orange
                Vec3::new(0.74, 0.62, 0.43),  // warm alloy
            ],
            use_urdf_colors: true,
            show_joint_axes: true,
            show_link_frames: false,
            helper_length: 0.15,
            joint_axis_color: Vec3::new(1.0, 0.37, 0.12),
            frame_axis_colors: [Vec3::new(0.95, 0.19, 0.17), Vec3::new(0.18, 0.84, 0.45), Vec3::new(0.22, 0.50, 1.0)],
            show_ground: true,
            show_grid: true,
            ground_extent: 0.0,
            grid_spacing: 0.25,
            ground_color: Vec3::new(0.018, 0.026, 0.038),
            grid_color: Vec3::new(0.035, 0.12, 0.15),
            grid_axis_color: Vec3::new(0.08, 0.29, 0.31),
            background_top: Vec3::new(0.012, 0.020, 0.034),
            background_horizon: Vec3::new(0.065, 0.115, 0.155),
            key_light: StudioLight {
                direction: Vec3::new(-0.45, -0.78, -0.52),
                color: Vec3::new(0.88, 0.93, 1.0),
                intensity: 1.15,
                ambient_intensity: 0.18,
            },
            fill_light: StudioLight {
                direction: Vec3::new(0.68, -0.22, 0.55),
                color: Vec3::new(0.22, 0.72, 0.78),
                intensity: 0.48,
                ambient_intensity: 0.04,
            },
            camera_mode: CameraMode::AutoFrame,
            camera_position: Vec3::new(3.6, 2.8, 4.5),
            camera_target: Vec3::new(0.0, 0.8, 0.0),
            field_of_view: std::f32::consts::FRAC_PI_4,
        }
    }

    /// Minimal engineering export: no floor, grid, or glyphs; URDF visuals remain intact.
    pub fn minimal() -> Self {
        let mut style = Self::studio();
        style.show_joint_axes = false;
        style.show_link_frames = false;
        style.show_ground = false;
        style.show_grid = false;
        style
    }

    /// Diagnostic mode with link triads and joint axes for frame/axis debugging.
    pub fn diagnostic() -> Self {
        let mut style = Self::minimal();
        style.show_joint_axes = true;
        style.show_link_frames = true;
        style
    }
}

impl Default for RobotStyle {
    fn default() -> Self {
        Self::studio()
    }
}

/// X3D export and live-scene construction options. Geometry/model data, appearance,
/// coordinates, asset policy, and transport are separate seams so later USD/Isaac
/// adapters do not have to reinterpret ROS or renderer details.
#[derive(Clone, Debug, PartialEq)]
pub struct X3dExportOptions {
    pub coordinate_frame: CoordinateFrame,
    pub asset_mode: AssetMode,
    pub max_embedded_asset_bytes: usize,
    pub style: RobotStyle,
    /// Emit standard X3D actuators: per movable joint a `ScalarInterpolator` relay
    /// (`RB_DRIVE_*`, set_fraction 0..1 across the joint's range) ROUTEd to an
    /// Orientation/PositionInterpolator that is exact over that range (mimic joints
    /// follow their source). Any X3D 4 browser can then pose the robot through the
    /// event graph with no host code. Off: the scene has no ROUTEs.
    pub actuators: bool,
    /// Draw collision geometry in a `Switch` (`RB_COLLISION_*`, `whichChoice -1`), so a
    /// viewer can toggle an x-ray of what the physics engine will see.
    pub collision_switch: bool,
}

impl Default for X3dExportOptions {
    fn default() -> Self {
        Self {
            coordinate_frame: CoordinateFrame::UrdfZUpToX3dYUp,
            asset_mode: AssetMode::Reference,
            max_embedded_asset_bytes: 64 * 1024 * 1024,
            style: RobotStyle::default(),
            actuators: true,
            collision_switch: true,
        }
    }
}

impl X3dExportOptions {
    fn validate(&self) -> Result<()> {
        let style = &self.style;
        if self.max_embedded_asset_bytes == 0 {
            return Err(BridgeError::model("/x3d/options", "max_embedded_asset_bytes must be positive"));
        }
        if !style.helper_length.is_finite() || style.helper_length <= 0.0 {
            return Err(BridgeError::model("/x3d/style", "helper_length must be finite and positive"));
        }
        if !style.ground_extent.is_finite() || style.ground_extent < 0.0 {
            return Err(BridgeError::model("/x3d/style", "ground_extent must be zero (auto) or positive"));
        }
        if !style.grid_spacing.is_finite() || style.grid_spacing <= 0.0 {
            return Err(BridgeError::model("/x3d/style", "grid_spacing must be finite and positive"));
        }
        if !style.field_of_view.is_finite() || !(0.1..2.8).contains(&style.field_of_view) {
            return Err(BridgeError::model("/x3d/style", "field_of_view must be between 0.1 and 2.8 radians"));
        }
        for (label, color) in [
            ("ground_color", style.ground_color),
            ("grid_color", style.grid_color),
            ("grid_axis_color", style.grid_axis_color),
            ("background_top", style.background_top),
            ("background_horizon", style.background_horizon),
            ("joint_axis_color", style.joint_axis_color),
            ("frame_axis_x", style.frame_axis_colors[0]),
            ("frame_axis_y", style.frame_axis_colors[1]),
            ("frame_axis_z", style.frame_axis_colors[2]),
        ] {
            validate_color(label, color)?;
        }
        validate_surface("default_material", style.default_material)?;
        for (name, material) in &style.material_overrides {
            validate_surface(name, *material)?;
        }
        for color in &style.palette {
            validate_color("palette", *color)?;
        }
        validate_light("key_light", style.key_light)?;
        validate_light("fill_light", style.fill_light)?;
        if !style.camera_position.is_finite() || !style.camera_target.is_finite() {
            return Err(BridgeError::model("/x3d/style", "camera position and target must be finite"));
        }
        Ok(())
    }
}

impl RobotModel {
    /// Export an X3D 4.1 XML scene. External mesh/texture URIs are retained verbatim.
    pub fn to_x3d(&self, pose: &Pose, options: &X3dExportOptions) -> Result<String> {
        generate_x3d(self, pose, options, None)
    }

    /// Export X3D with a pluggable resolver. Set `asset_mode = InlineData` for
    /// self-contained, deterministic mesh and texture data URLs.
    pub fn to_x3d_with_assets(
        &self,
        pose: &Pose,
        options: &X3dExportOptions,
        resolver: &dyn AssetResolver,
    ) -> Result<String> {
        generate_x3d(self, pose, options, Some(resolver))
    }

    pub fn instantiate(&self, options: X3dExportOptions) -> Result<RobotInstance> {
        RobotInstance::new(self.clone(), options)
    }

    pub fn instantiate_with_assets(
        &self,
        options: X3dExportOptions,
        resolver: &dyn AssetResolver,
    ) -> Result<RobotInstance> {
        RobotInstance::new_with_assets(self.clone(), options, resolver)
    }
}

/// A live, already-parsed X3D scene with stable link/joint transform bindings.
/// Update it in place each render tick; no XML reparse or mesh rebuild is needed.
#[derive(Debug)]
pub struct RobotInstance {
    model: RobotModel,
    scene: Scene,
    joint_nodes: BTreeMap<String, u32>,
    current_pose: Pose,
    options: X3dExportOptions,
}

impl RobotInstance {
    pub fn new(model: RobotModel, options: X3dExportOptions) -> Result<Self> {
        Self::new_inner(model, options, None)
    }

    pub fn new_with_assets(model: RobotModel, options: X3dExportOptions, resolver: &dyn AssetResolver) -> Result<Self> {
        Self::new_inner(model, options, Some(resolver))
    }

    fn new_inner(model: RobotModel, options: X3dExportOptions, resolver: Option<&dyn AssetResolver>) -> Result<Self> {
        let needs_resolution = model.links().values().any(|link| {
            link.visuals.iter().any(|visual| {
                let mesh_uri = match &visual.geometry {
                    Geometry::Mesh { filename, .. } => Some(filename.as_str()),
                    _ => None,
                };
                mesh_uri
                    .into_iter()
                    .chain(visual.material.as_ref().and_then(|material| material.texture.as_deref()))
                    .any(|uri| !uri.starts_with("data:"))
            })
        });
        if needs_resolution && options.asset_mode != AssetMode::InlineData {
            return Err(BridgeError::asset(
                "robot model",
                "in-memory live scenes with external assets need asset_mode=InlineData",
            ));
        }
        if needs_resolution && resolver.is_none() {
            return Err(BridgeError::asset("robot model", "external live-scene assets require an AssetResolver"));
        }
        let current_pose = model.home_pose();
        let xml = generate_x3d(&model, &current_pose, &options, resolver)?;
        let scene = x3d_scene::parse_str_with(&xml, &LoadOptions { strict: true, ..LoadOptions::default() })?;
        let mut joint_nodes = BTreeMap::new();

        for joint in model.joints().iter().filter(|joint| joint.kind.is_scalar()) {
            let def = joint_motion_def(&joint.name);
            let anim = scene.anim_node(&def).ok_or_else(|| {
                BridgeError::model(format!("/robot/joint[{}]", joint.name), "X3D live binding was not created")
            })?;
            let AnimNode::Target(Target::Transform { nodes, .. }) = anim else {
                return Err(BridgeError::model(
                    format!("/robot/joint[{}]", joint.name),
                    "X3D joint binding is not a Transform target",
                ));
            };
            let Some(&node) = nodes.first() else {
                return Err(BridgeError::model(
                    format!("/robot/joint[{}]", joint.name),
                    "X3D joint Transform has no scene node",
                ));
            };
            joint_nodes.insert(joint.name.clone(), node);
        }

        Ok(Self { model, scene, joint_nodes, current_pose, options })
    }

    pub fn model(&self) -> &RobotModel {
        &self.model
    }

    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// Mutable scene access for host-side renderer options or additional scene edits.
    pub fn scene_mut(&mut self) -> &mut Scene {
        &mut self.scene
    }

    pub fn current_pose(&self) -> &Pose {
        &self.current_pose
    }

    pub fn options(&self) -> &X3dExportOptions {
        &self.options
    }

    /// Apply a complete or partial pose atomically. Mimic joints are resolved;
    /// invalid limits or unknown names leave the last rendered frame untouched.
    pub fn set_pose(&mut self, pose: &Pose) -> Result<()> {
        let values = self.model.resolve_joint_positions(pose, JointLimitPolicy::Reject)?;
        let mut updates = Vec::with_capacity(self.joint_nodes.len());
        for joint in self.model.joints().iter().filter(|joint| joint.kind.is_scalar()) {
            let value = values.get(&joint.name).copied().unwrap_or(0.0);
            let motion = joint_motion(joint, value)?;
            let Some(&node_index) = self.joint_nodes.get(&joint.name) else {
                return Err(BridgeError::model(
                    format!("/robot/joint[{}]", joint.name),
                    "live scene lost its joint binding",
                ));
            };
            let Some(node) = self.scene.nodes.get(node_index as usize) else {
                return Err(BridgeError::model("/x3d/scene", "joint transform node index is out of range"));
            };
            if !matches!(node.local, Local::Trs(_)) {
                return Err(BridgeError::model("/x3d/scene", "joint binding is not a mutable Transform"));
            }
            updates.push((node_index, motion));
        }

        for (node_index, motion) in updates {
            let node = &mut self.scene.nodes[node_index as usize];
            let Local::Trs(Trs { translation, rotation, .. }) = &mut node.local else {
                unreachable!("validated mutable Transform above")
            };
            *translation = motion.translation;
            *rotation = motion.rotation;
        }
        self.scene.update_worlds();
        self.scene.update_light_worlds();
        self.current_pose = pose.clone();
        Ok(())
    }

    /// Apply the latest state held by a [`JointStateAdapter`]. Returns false until
    /// the adapter has accepted its first message.
    pub fn apply_joint_state(&mut self, adapter: &JointStateAdapter) -> Result<bool> {
        let Some(state) = adapter.latest() else { return Ok(false) };
        self.set_pose(&state.pose)?;
        Ok(true)
    }
}

fn generate_x3d(
    model: &RobotModel,
    pose: &Pose,
    options: &X3dExportOptions,
    resolver: Option<&dyn AssetResolver>,
) -> Result<String> {
    options.validate()?;
    let link_poses = model.forward_with_limits(pose, JointLimitPolicy::Reject)?;
    let joint_positions = model.resolve_joint_positions(pose, JointLimitPolicy::Reject)?;
    let bounds = estimate_bounds(model, &link_poses, options.coordinate_frame);
    let (camera_position, camera_target) = camera_for(bounds, &options.style);
    let ground_extent = ground_extent(bounds, &options.style);
    let mut x3d = String::with_capacity(65_536);
    let mut live = LiveNames::default();

    x3d.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    x3d.push_str("<X3D profile='Immersive' version='4.1'>\n<head>\n");
    x3d.push_str("<component name='Networking' level='4'/>\n");
    x3d.push_str("<meta name='generator' content='x3d-robotics/0.2'/>\n");
    x3d.push_str(&format!("<meta name='x3d-robotics.schema' content='{SCHEMA}'/>\n"));
    x3d.push_str(
        "<meta name='description' content='URDF robot description carried losslessly in X3D metadata, with live joint bindings.'/>\n",
    );
    x3d.push_str("</head>\n<Scene>\n");
    write_scene_preamble(&mut x3d, model, camera_position, camera_target, options);

    if options.style.show_ground {
        write_stage(&mut x3d, bounds, ground_extent, &options.style);
    }

    let basis = options.coordinate_frame.rotation();
    x3d.push_str(&format!("<Transform DEF='RB_ROBOT_ROOT' rotation='{}'>\n", rotation(basis)));
    {
        let mut m = Meta::set(&mut x3d, "metadata", "org.x3d.robotics.robot");
        m.string("robot.schema", SCHEMA);
        m.string("robot.name", model.name());
        m.string("robot.root", model.root());
        m.string(
            "robot.coordinate_frame",
            match options.coordinate_frame {
                CoordinateFrame::UrdfZUpToX3dYUp => "urdf-z-up-to-x3d-y-up",
                CoordinateFrame::Identity => "identity",
            },
        );
        m.strings("urdf.extensions", model.extensions());
        m.end();
    }
    write_link(model, model.root(), &joint_positions, options, resolver, 0, &mut live, &mut x3d)?;
    x3d.push_str("</Transform>\n");

    if options.actuators {
        write_actuators(model, &mut x3d)?;
    }
    // Event-graph handles for hosts (x3d.wgpu `Viewer::handle`, net.rs): every joint
    // motion Transform, link material and collision Switch, with or without ROUTEs.
    x3d.push_str("<WorldInfo DEF='RB_LIVE' title='x3d-robotics live bindings'>\n");
    x3d.push_str(&format!(
        "<MetadataString containerField='metadata' name='sync' value='{}'/>\n",
        xml_single_attr(&live.all().map(x3d_mfstring).collect::<Vec<_>>().join(" "))
    ));
    x3d.push_str("</WorldInfo>\n");
    x3d.push_str("</Scene>\n</X3D>\n");
    Ok(x3d)
}

/// Semantic schema of the metadata this module writes and [`RobotModel::from_x3d`] reads.
pub const SCHEMA: &str = "urn:x3d-robotics:2";

/// DEF names a host can address live.
#[derive(Default)]
struct LiveNames {
    motions: Vec<String>,
    materials: Vec<String>,
    collisions: Vec<String>,
}

impl LiveNames {
    fn all(&self) -> impl Iterator<Item = &str> {
        self.motions.iter().chain(&self.materials).chain(&self.collisions).map(String::as_str)
    }
}

/// Writer for typed X3D metadata (19775-1 7.4): a MetadataSet and its values.
/// Numbers use Rust's shortest round-trip formatting, so f32/f64 survive exactly.
struct Meta<'a> {
    out: &'a mut String,
}

impl<'a> Meta<'a> {
    fn set(out: &'a mut String, container: &str, name: &str) -> Self {
        out.push_str(&format!("<MetadataSet containerField='{container}' name='{}'>\n", xml_single_attr(name)));
        Self { out }
    }

    fn child(&mut self, name: &str) -> Meta<'_> {
        Meta::set(self.out, "value", name)
    }

    fn string(&mut self, name: &str, value: &str) {
        self.strings(name, &[value]);
    }

    fn strings<S: AsRef<str>>(&mut self, name: &str, values: &[S]) {
        if values.is_empty() {
            return;
        }
        let joined = values.iter().map(|value| x3d_mfstring(value.as_ref())).collect::<Vec<_>>().join(" ");
        self.out.push_str(&format!(
            "<MetadataString containerField='value' name='{}' value='{}'/>\n",
            xml_single_attr(name),
            xml_single_attr(&joined)
        ));
    }

    fn doubles(&mut self, name: &str, values: &[f64]) {
        let joined = values.iter().map(|value| format!("{value}")).collect::<Vec<_>>().join(" ");
        self.out.push_str(&format!(
            "<MetadataDouble containerField='value' name='{}' value='{joined}'/>\n",
            xml_single_attr(name)
        ));
    }

    fn double(&mut self, name: &str, value: Option<f64>) {
        if let Some(value) = value {
            self.doubles(name, &[value]);
        }
    }

    fn floats(&mut self, name: &str, values: &[f32]) {
        let joined = values.iter().map(|value| format!("{value}")).collect::<Vec<_>>().join(" ");
        self.out.push_str(&format!(
            "<MetadataFloat containerField='value' name='{}' value='{joined}'/>\n",
            xml_single_attr(name)
        ));
    }

    /// A rigid transform: translation then quaternion x y z w, exactly as held in memory.
    fn transform(&mut self, name: &str, t: Transform3) {
        let (q, p) = (t.rotation, t.translation);
        self.floats(name, &[p.x, p.y, p.z, q.x, q.y, q.z, q.w]);
    }

    fn geometry(&mut self, geometry: &Geometry) {
        match geometry {
            Geometry::Box { size } => {
                self.string("urdf.geometry", "box");
                self.floats("urdf.size", &size.to_array());
            }
            Geometry::Sphere { radius } => {
                self.string("urdf.geometry", "sphere");
                self.floats("urdf.radius", &[*radius]);
            }
            Geometry::Cylinder { radius, length } => {
                self.string("urdf.geometry", "cylinder");
                self.floats("urdf.radius", &[*radius]);
                self.floats("urdf.length", &[*length]);
            }
            Geometry::Mesh { filename, scale } => {
                self.string("urdf.geometry", "mesh");
                self.string("urdf.filename", filename);
                self.floats("urdf.scale", &scale.to_array());
            }
        }
    }

    fn end(self) {
        self.out.push_str("</MetadataSet>\n");
    }
}

fn write_joint_metadata(out: &mut String, joint: &Joint, document_index: usize) {
    let mut m = Meta::set(out, "metadata", "org.x3d.robotics.joint");
    m.string("urdf.joint_name", &joint.name);
    // X3D nests joints in tree order; this keeps the URDF's own order.
    m.out.push_str(&format!("<MetadataInteger containerField='value' name='urdf.index' value='{document_index}'/>\n"));
    m.string("urdf.joint_type", joint.kind.urdf_name());
    m.string("urdf.parent_link", &joint.parent);
    m.string("urdf.child_link", &joint.child);
    m.transform("urdf.origin", joint.origin);
    m.floats("urdf.axis", &joint.axis.to_array());
    m.string("usd.prim_path", &format!("/Robot/joints/{}", usd_identifier(&joint.name)));
    let limit = joint.limit;
    if limit != crate::model::JointLimit::default() {
        let mut l = m.child("urdf.limit");
        l.double("lower", limit.lower);
        l.double("upper", limit.upper);
        l.double("effort", limit.effort);
        l.double("velocity", limit.velocity);
        l.end();
    }
    if let Some(mimic) = &joint.mimic {
        let mut l = m.child("urdf.mimic");
        l.string("joint", &mimic.joint);
        l.doubles("multiplier", &[mimic.multiplier]);
        l.doubles("offset", &[mimic.offset]);
        l.end();
    }
    if let Some(dynamics) = &joint.dynamics {
        let mut l = m.child("urdf.dynamics");
        l.double("damping", dynamics.damping);
        l.double("friction", dynamics.friction);
        let extra: Vec<String> = dynamics.extra.iter().map(|(key, value)| format!("{key}={value}")).collect();
        l.strings("extra", &extra);
        l.end();
    }
    if let Some(safety) = &joint.safety {
        let mut l = m.child("urdf.safety_controller");
        l.double("soft_lower_limit", safety.soft_lower_limit);
        l.double("soft_upper_limit", safety.soft_upper_limit);
        l.double("k_position", safety.k_position);
        l.double("k_velocity", safety.k_velocity);
        l.end();
    }
    m.strings("urdf.extensions", &joint.extensions);
    m.end();
}

#[allow(clippy::too_many_arguments)]
fn write_link(
    model: &RobotModel,
    link_name: &str,
    positions: &BTreeMap<String, f64>,
    options: &X3dExportOptions,
    resolver: Option<&dyn AssetResolver>,
    depth: usize,
    live: &mut LiveNames,
    out: &mut String,
) -> Result<()> {
    if depth > 80 {
        return Err(BridgeError::model(
            format!("/robot/link[{link_name}]"),
            "X3D transform nesting exceeds 80 links; split the kinematic graph into submodels",
        ));
    }
    let link = model.links().get(link_name).ok_or_else(|| {
        BridgeError::model(format!("/robot/link[{link_name}]"), "link disappeared after model validation")
    })?;
    out.push_str(&format!("<Transform DEF='{}'>\n", link_def(link_name)));
    {
        let mut m = Meta::set(out, "metadata", "org.x3d.robotics.link");
        m.string("urdf.link_name", link_name);
        m.string("usd.prim_path", &format!("/Robot/{}", usd_identifier(link_name)));
        if let Some(inertial) = &link.inertial {
            let mut i = m.child("urdf.inertial");
            i.doubles("mass", &[inertial.mass]);
            i.transform("origin", inertial.origin);
            let t = inertial.inertia;
            i.doubles("inertia", &[t.ixx, t.ixy, t.ixz, t.iyy, t.iyz, t.izz]);
            i.end();
        }
        m.strings("urdf.extensions", &link.extensions);
        m.end();
    }

    if options.style.show_link_frames {
        write_frame_axes(out, options.style.helper_length, options.style.frame_axis_colors);
    }
    for (index, visual) in link.visuals.iter().enumerate() {
        let material_def = def_token(&format!("RB_MAT_{index}_"), link_name);
        write_visual(link_name, visual, &material_def, options, resolver, out)?;
        live.materials.push(material_def);
    }
    if !link.collisions.is_empty() {
        write_collisions(link_name, link, options, resolver, live, out)?;
    }

    for joint in model.child_joints(link_name) {
        out.push_str(&format!(
            "<Transform translation='{}' rotation='{}'>\n",
            vec3(joint.origin.translation),
            rotation(joint.origin.rotation)
        ));
        let document_index = model.joints().iter().position(|j| std::ptr::eq(j, joint)).unwrap_or(0);
        write_joint_metadata(out, joint, document_index);

        if options.style.show_joint_axes {
            write_joint_glyph(out, joint, options.style.helper_length, options.style.joint_axis_color);
        }

        if joint.kind.is_scalar() {
            let value = positions.get(&joint.name).copied().unwrap_or(0.0);
            let motion = joint_motion(joint, value)?;
            let motion_def = joint_motion_def(&joint.name);
            out.push_str(&format!(
                "<Transform DEF='{motion_def}' translation='{}' rotation='{}'>\n",
                vec3(motion.translation),
                rotation(motion.rotation),
            ));
            live.motions.push(motion_def);
            write_link(model, &joint.child, positions, options, resolver, depth + 1, live, out)?;
            out.push_str("</Transform>\n");
        } else if joint.kind.is_fixed() {
            write_link(model, &joint.child, positions, options, resolver, depth + 1, live, out)?;
        } else {
            return Err(BridgeError::UnsupportedJoint {
                joint: joint.name.clone(),
                kind: joint.kind.urdf_name().to_owned(),
            });
        }
        out.push_str("</Transform>\n");
    }
    out.push_str("</Transform>\n");
    Ok(())
}

fn write_visual(
    link_name: &str,
    visual: &Visual,
    material_def: &str,
    options: &X3dExportOptions,
    resolver: Option<&dyn AssetResolver>,
    out: &mut String,
) -> Result<()> {
    out.push_str(&format!(
        "<Transform translation='{}' rotation='{}'>\n",
        vec3(visual.origin.translation),
        rotation(visual.origin.rotation),
    ));
    {
        let mut m = Meta::set(out, "metadata", "org.x3d.robotics.visual");
        if let Some(name) = &visual.name {
            m.string("urdf.name", name);
        }
        m.transform("urdf.origin", visual.origin);
        m.geometry(&visual.geometry);
        if let Some(material) = &visual.material {
            let mut l = m.child("urdf.material");
            if let Some(name) = &material.name {
                l.string("name", name);
            }
            if let Some(color) = material.color {
                l.floats("rgba", &color.to_array());
            }
            if let Some(texture) = &material.texture {
                l.string("texture", texture);
            }
            l.end();
        }
        m.end();
    }
    let (surface, transparency, texture) = resolve_material(link_name, visual.material.as_ref(), &options.style);
    let appearance = Appearance { surface, transparency, texture: texture.as_deref(), def: Some(material_def) };
    write_shape(out, &visual.geometry, &appearance, options, resolver)?;
    out.push_str("</Transform>\n");
    Ok(())
}

struct Appearance<'a> {
    surface: SurfaceStyle,
    transparency: f32,
    texture: Option<&'a str>,
    def: Option<&'a str>,
}

fn write_shape(
    out: &mut String,
    geometry: &Geometry,
    appearance: &Appearance<'_>,
    options: &X3dExportOptions,
    resolver: Option<&dyn AssetResolver>,
) -> Result<()> {
    match geometry {
        Geometry::Box { size } => {
            out.push_str("<Shape>\n");
            write_appearance(out, appearance, options, resolver)?;
            out.push_str(&format!("<Box size='{}'/>\n</Shape>\n", vec3(*size)));
        }
        Geometry::Sphere { radius } => {
            out.push_str("<Shape>\n");
            write_appearance(out, appearance, options, resolver)?;
            out.push_str(&format!("<Sphere radius='{}'/>\n</Shape>\n", f(*radius)));
        }
        Geometry::Cylinder { radius, length } => {
            // X3D's Cylinder axis is +Y; URDF's is +Z. This local turn preserves the URDF visual frame.
            out.push_str(&format!("<Transform rotation='{}'>\n", rotation(Quat::from_rotation_x(FRAC_PI_2))));
            out.push_str("<Shape>\n");
            write_appearance(out, appearance, options, resolver)?;
            out.push_str(&format!(
                "<Cylinder radius='{}' height='{}'/>\n</Shape>\n</Transform>\n",
                f(*radius),
                f(*length),
            ));
        }
        Geometry::Mesh { filename, scale } => {
            let url = asset_url(filename, AssetKind::Mesh, options, resolver)?;
            out.push_str(&format!("<Transform scale='{}'>\n<Shape>\n", vec3(*scale)));
            write_appearance(out, appearance, options, resolver)?;
            out.push_str(&format!(
                "<InlineGeometry url='{}' smooth='true' solid='true'/>\n</Shape>\n</Transform>\n",
                xml_single_attr(&x3d_mfstring(&viewer_url(&url))),
            ));
        }
    }
    Ok(())
}

/// What an X3D viewer can open: `package://pkg/path` becomes the relative `pkg/path`
/// (the original URI stays in the metadata).
fn viewer_url(url: &str) -> String {
    url.strip_prefix("package://").map_or_else(|| url.to_owned(), str::to_owned)
}

fn write_collisions(
    link_name: &str,
    link: &crate::model::Link,
    options: &X3dExportOptions,
    resolver: Option<&dyn AssetResolver>,
    live: &mut LiveNames,
    out: &mut String,
) -> Result<()> {
    let def = def_token("RB_COLLISION_", link_name);
    if options.collision_switch {
        out.push_str(&format!("<Switch DEF='{def}' whichChoice='-1'>\n<Group>\n"));
        live.collisions.push(def);
    }
    for collision in &link.collisions {
        out.push_str(&format!(
            "<Transform translation='{}' rotation='{}'>\n",
            vec3(collision.origin.translation),
            rotation(collision.origin.rotation)
        ));
        let mut m = Meta::set(out, "metadata", "org.x3d.robotics.collision");
        if let Some(name) = &collision.name {
            m.string("urdf.name", name);
        }
        m.transform("urdf.origin", collision.origin);
        m.geometry(&collision.geometry);
        m.end();
        if options.collision_switch {
            let x_ray = SurfaceStyle {
                base_color: Vec3::new(0.10, 0.85, 1.0),
                metallic: 0.0,
                roughness: 1.0,
                emissive: Vec3::new(0.02, 0.32, 0.42),
            };
            let appearance = Appearance { surface: x_ray, transparency: 0.62, texture: None, def: None };
            write_shape(out, &collision.geometry, &appearance, options, resolver)?;
        }
        out.push_str("</Transform>\n");
    }
    if options.collision_switch {
        out.push_str("</Group>\n</Switch>\n");
    }
    Ok(())
}

/// Standard-node actuators: for each movable joint, an interpolator that turns a
/// fraction in 0..1 (lower..upper) into the joint's motion, sampled every ≤ 45°, so
/// SLERP between neighbouring keys (same axis, < 180° apart) is exact.
fn write_actuators(model: &RobotModel, out: &mut String) -> Result<()> {
    out.push_str("<Group DEF='RB_ACTUATORS'>\n");
    let mut routes = String::new();
    for joint in model.joints().iter().filter(|joint| joint.kind.is_scalar() && joint.mimic.is_none()) {
        let (lower, upper) = actuator_range(joint);
        let drive = def_token("RB_DRIVE_", &joint.name);
        out.push_str(&format!(
            "<ScalarInterpolator DEF='{drive}' key='0 1' keyValue='0 1'>\n<MetadataSet containerField='metadata' name='org.x3d.robotics.actuator'>\n<MetadataString containerField='value' name='urdf.joint_name' value='{}'/>\n<MetadataDouble containerField='value' name='range' value='{lower} {upper}'/>\n</MetadataSet>\n</ScalarInterpolator>\n",
            xml_single_attr(&x3d_mfstring(&joint.name))
        ));
        // The driver and every joint that mimics it, at any depth.
        let mut followers = vec![(joint, 1.0_f64, 0.0_f64)];
        let mut index = 0;
        while index < followers.len() {
            let (source, multiplier, offset) = followers[index];
            for follower in model.joints().iter().filter(|j| j.mimic.as_ref().is_some_and(|m| m.joint == source.name)) {
                let mimic = follower.mimic.as_ref().expect("filtered on mimic");
                followers.push((follower, multiplier * mimic.multiplier, offset * mimic.multiplier + mimic.offset));
            }
            index += 1;
        }
        for (target, multiplier, offset) in followers {
            let act = def_token("RB_ACT_", &target.name);
            let segments = match target.kind {
                JointKind::Prismatic => 1,
                // ≤ 45° per key keeps SLERP exact; the cap bounds what a hostile range can allocate.
                _ => (((upper - lower) * multiplier.abs()) / std::f64::consts::FRAC_PI_4).ceil().clamp(1.0, 4096.0)
                    as usize,
            };
            let mut keys = Vec::with_capacity(segments + 1);
            let mut values = Vec::with_capacity(segments + 1);
            for k in 0..=segments {
                let fraction = k as f64 / segments as f64;
                let q = (lower + fraction * (upper - lower)) * multiplier + offset;
                let motion = joint_motion(target, q)?;
                keys.push(format!("{fraction}"));
                values.push(if target.kind == JointKind::Prismatic {
                    vec3(motion.translation)
                } else {
                    rotation_about(target.axis, q as f32)
                });
            }
            let (node, field) = if target.kind == JointKind::Prismatic {
                ("PositionInterpolator", "translation")
            } else {
                ("OrientationInterpolator", "rotation")
            };
            out.push_str(&format!("<{node} DEF='{act}' key='{}' keyValue='{}'/>\n", keys.join(" "), values.join(", ")));
            routes.push_str(&format!(
                "<ROUTE fromNode='{drive}' fromField='value_changed' toNode='{act}' toField='set_fraction'/>\n"
            ));
            routes.push_str(&format!(
                "<ROUTE fromNode='{act}' fromField='value_changed' toNode='{}' toField='{field}'/>\n",
                joint_motion_def(&target.name)
            ));
        }
    }
    out.push_str("</Group>\n");
    out.push_str(&routes);
    Ok(())
}

/// The joint range an actuator spans: URDF limits, or one turn for continuous joints.
pub(crate) fn actuator_range(joint: &Joint) -> (f64, f64) {
    use std::f64::consts::PI;
    match (joint.kind.clone(), joint.limit.lower, joint.limit.upper) {
        (JointKind::Continuous, _, _) => (-PI, PI),
        (_, Some(lower), Some(upper)) if upper > lower => (lower, upper),
        (JointKind::Prismatic, _, _) => (-1.0, 1.0),
        _ => (-PI, PI),
    }
}

/// Axis-angle text that keeps the joint's own axis (and sign of the angle), so
/// consecutive interpolator keys share an axis.
fn rotation_about(axis: Vec3, angle: f32) -> String {
    format!("{} {} {} {}", f(axis.x), f(axis.y), f(axis.z), f(angle))
}

/// A USD prim name: `[A-Za-z_][A-Za-z0-9_]*`; anything else becomes `_xHH`.
pub fn usd_identifier(name: &str) -> String {
    let mut id = String::with_capacity(name.len());
    for (index, ch) in name.chars().enumerate() {
        if ch.is_ascii_alphanumeric() && !(index == 0 && ch.is_ascii_digit()) || ch == '_' {
            id.push(ch);
        } else {
            for byte in ch.to_string().bytes() {
                id.push_str(&format!("_x{byte:02X}"));
            }
        }
    }
    if id.is_empty() { "_".into() } else { id }
}

fn write_scene_preamble(
    out: &mut String,
    model: &RobotModel,
    camera_position: Vec3,
    camera_target: Vec3,
    options: &X3dExportOptions,
) {
    let style = &options.style;
    out.push_str(&format!(
        "<WorldInfo title='{}' info='{}'/>\n",
        xml_single_attr(&model.name),
        xml_single_attr(&x3d_mfstring("generated by x3d-robotics; semantic schema urn:x3d-robotics:1")),
    ));
    out.push_str("<NavigationInfo headlight='false' type='\"EXAMINE\" \"ANY\"'/>\n");
    out.push_str(&format!(
        "<Background skyColor='{} {}' skyAngle='1.28' groundColor='0.015 0.021 0.031' groundAngle='1.34'/>\n",
        vec3(style.background_top),
        vec3(style.background_horizon),
    ));
    let view_rotation = look_at(camera_position, camera_target);
    out.push_str(&format!(
        "<Viewpoint DEF='RB_OVERVIEW' description='Robot studio' position='{}' orientation='{}' centerOfRotation='{}' fieldOfView='{}'/>\n",
        vec3(camera_position),
        rotation(view_rotation),
        vec3(camera_target),
        f(style.field_of_view),
    ));
    write_light(out, style.key_light, true);
    write_light(out, style.fill_light, false);
}

fn write_light(out: &mut String, light: StudioLight, casts_shadows: bool) {
    out.push_str(&format!(
        "<DirectionalLight direction='{}' color='{}' intensity='{}' ambientIntensity='{}' shadows='{}' shadowIntensity='0.55'/>\n",
        vec3(light.direction.normalize_or_zero()),
        vec3(light.color),
        f(light.intensity),
        f(light.ambient_intensity),
        casts_shadows,
    ));
}

fn write_appearance(
    out: &mut String,
    appearance: &Appearance<'_>,
    options: &X3dExportOptions,
    resolver: Option<&dyn AssetResolver>,
) -> Result<()> {
    let surface = appearance.surface;
    out.push_str("<Appearance>\n");
    let def = appearance.def.map_or_else(String::new, |def| format!("DEF='{def}' "));
    out.push_str(&format!(
        "<PhysicalMaterial {def}baseColor='{}' metallic='{}' roughness='{}' emissiveColor='{}' transparency='{}'/>\n",
        vec3(surface.base_color),
        f(surface.metallic),
        f(surface.roughness),
        vec3(surface.emissive),
        f(appearance.transparency),
    ));
    if let Some(texture) = appearance.texture {
        let url = asset_url(texture, AssetKind::Texture, options, resolver)?;
        out.push_str(&format!(
            "<ImageTexture url='{}' repeatS='true' repeatT='true'/>\n",
            xml_single_attr(&x3d_mfstring(&viewer_url(&url))),
        ));
    }
    out.push_str("</Appearance>\n");
    Ok(())
}

fn resolve_material(
    link_name: &str,
    material: Option<&UrdfMaterial>,
    style: &RobotStyle,
) -> (SurfaceStyle, f32, Option<String>) {
    let material_name = material.and_then(|material| material.name.as_deref());
    if let Some(override_style) = material_name.and_then(|name| style.material_overrides.get(name)) {
        let alpha = material.and_then(|material| material.color).map_or(1.0, |color| color.w);
        return (*override_style, 1.0 - alpha, material.and_then(|material| material.texture.clone()));
    }

    let mut surface = style.default_material;
    if let Some(color) = material.and_then(|material| material.color) {
        if style.use_urdf_colors {
            surface.base_color = color.truncate();
        } else if !style.palette.is_empty() {
            surface.base_color = style.palette[stable_hash(link_name) as usize % style.palette.len()];
        }
        return (surface, 1.0 - color.w, material.and_then(|material| material.texture.clone()));
    }

    if !style.palette.is_empty() {
        let key = material_name.unwrap_or(link_name);
        surface.base_color = style.palette[stable_hash(key) as usize % style.palette.len()];
    }
    (surface, 0.0, material.and_then(|material| material.texture.clone()))
}

fn write_joint_glyph(out: &mut String, joint: &Joint, length: f32, color: Vec3) {
    match &joint.kind {
        JointKind::Revolute | JointKind::Continuous => {
            let axis = joint.axis.normalize_or_zero();
            let helper = if axis.dot(Vec3::X).abs() < 0.8 { Vec3::X } else { Vec3::Y };
            let u = axis.cross(helper).normalize_or_zero();
            let v = axis.cross(u).normalize_or_zero();
            let radius = length * 0.31;
            let segments = 36usize;
            let points: Vec<_> = (0..segments)
                .map(|index| {
                    let angle = TAU * index as f32 / segments as f32;
                    u * (radius * angle.cos()) + v * (radius * angle.sin())
                })
                .collect();
            let edges: Vec<_> = (0..segments).map(|index| (index, (index + 1) % segments)).collect();
            write_line_shape(out, &points, &edges, color, 1.45);
            let tip = axis * (length * 0.52);
            write_line_shape(out, &[Vec3::ZERO, tip], &[(0, 1)], color, 1.75);
        }
        JointKind::Prismatic => {
            let axis = joint.axis.normalize_or_zero();
            let helper = if axis.dot(Vec3::X).abs() < 0.8 { Vec3::X } else { Vec3::Y };
            let u = axis.cross(helper).normalize_or_zero();
            let half = length * 0.43;
            let points = vec![
                -axis * half,
                axis * half,
                -axis * half + u * (length * 0.12),
                -axis * half - u * (length * 0.12),
                axis * half + u * (length * 0.12),
                axis * half - u * (length * 0.12),
            ];
            write_line_shape(out, &points, &[(0, 1), (2, 3), (4, 5)], color, 1.7);
        }
        _ => {}
    }
}

fn write_frame_axes(out: &mut String, length: f32, colors: [Vec3; 3]) {
    for (axis, color) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().zip(colors) {
        let end = axis * length;
        write_line_shape(out, &[Vec3::ZERO, end], &[(0, 1)], color, 1.35);
    }
}

fn write_line_shape(out: &mut String, points: &[Vec3], edges: &[(usize, usize)], color: Vec3, width: f32) {
    out.push_str("<Shape><Appearance>");
    out.push_str(&format!(
        "<Material emissiveColor='{}' diffuseColor='{}'/><LineProperties applied='true' linewidthScaleFactor='{}'/>",
        vec3(color),
        vec3(color),
        f(width),
    ));
    out.push_str("</Appearance><IndexedLineSet coordIndex='");
    for &(start, end) in edges {
        out.push_str(&format!("{start} {end} -1 "));
    }
    out.push_str("'><Coordinate point='");
    for (index, point) in points.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&vec3(*point));
    }
    out.push_str("'/></IndexedLineSet></Shape>\n");
}

fn write_stage(out: &mut String, bounds: Bounds, extent: f32, style: &RobotStyle) {
    let floor_y = bounds.min.y - 0.008;
    let thickness = 0.055;
    out.push_str("<Transform DEF='RB_STAGE'>\n");
    out.push_str(&format!(
        "<Transform translation='0 {} 0'><Shape><Appearance><PhysicalMaterial baseColor='{}' metallic='0.08' roughness='0.88'/></Appearance><Box size='{} {} {}'/></Shape></Transform>\n",
        f(floor_y - thickness * 0.5),
        vec3(style.ground_color),
        f(extent * 2.0),
        f(thickness),
        f(extent * 2.0),
    ));

    if style.show_grid {
        let y = floor_y + 0.001;
        let count = (extent / style.grid_spacing).ceil().min(96.0) as i32;
        let mut minor_points = Vec::new();
        let mut minor_edges = Vec::new();
        let mut axis_points = Vec::new();
        let mut axis_edges = Vec::new();
        for index in -count..=count {
            let coordinate = index as f32 * style.grid_spacing;
            let target_points = if index == 0 { &mut axis_points } else { &mut minor_points };
            let target_edges = if index == 0 { &mut axis_edges } else { &mut minor_edges };
            let base = target_points.len();
            target_points.extend([
                Vec3::new(coordinate, y, -extent),
                Vec3::new(coordinate, y, extent),
                Vec3::new(-extent, y, coordinate),
                Vec3::new(extent, y, coordinate),
            ]);
            target_edges.extend([(base, base + 1), (base + 2, base + 3)]);
        }
        write_line_shape(out, &minor_points, &minor_edges, style.grid_color, 0.85);
        write_line_shape(out, &axis_points, &axis_edges, style.grid_axis_color, 1.35);
    }
    out.push_str("</Transform>\n");
}

#[derive(Clone, Copy)]
struct Bounds {
    min: Vec3,
    max: Vec3,
}

fn estimate_bounds(model: &RobotModel, poses: &BTreeMap<String, Transform3>, frame: CoordinateFrame) -> Bounds {
    let root = frame.matrix();
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for link in model.links().values() {
        let Some(link_pose) = poses.get(&link.name) else { continue };
        for visual in &link.visuals {
            let extent = match &visual.geometry {
                Geometry::Box { size } => *size * 0.5,
                Geometry::Sphere { radius } => Vec3::splat(*radius),
                Geometry::Cylinder { radius, length } => Vec3::new(*radius, *radius, *length * 0.5),
                Geometry::Mesh { scale, .. } => scale.abs() * 0.5,
            };
            let matrix = root * link_pose.matrix() * visual.origin.matrix();
            for corner in 0..8 {
                let local = Vec3::new(
                    if corner & 1 == 0 { -extent.x } else { extent.x },
                    if corner & 2 == 0 { -extent.y } else { extent.y },
                    if corner & 4 == 0 { -extent.z } else { extent.z },
                );
                let point = matrix.transform_point3(local);
                min = min.min(point);
                max = max.max(point);
            }
        }
    }
    if !min.is_finite() || !max.is_finite() {
        Bounds { min: Vec3::splat(-0.5), max: Vec3::splat(0.5) }
    } else {
        Bounds { min, max }
    }
}

fn ground_extent(bounds: Bounds, style: &RobotStyle) -> f32 {
    if style.ground_extent > 0.0 {
        return style.ground_extent;
    }
    let size = bounds.max - bounds.min;
    (size.x.max(size.z).max(1.8) * 1.7).clamp(2.5, 40.0)
}

fn camera_for(bounds: Bounds, style: &RobotStyle) -> (Vec3, Vec3) {
    if style.camera_mode == CameraMode::Fixed {
        return (style.camera_position, style.camera_target);
    }
    let target = (bounds.min + bounds.max) * 0.5;
    let radius = ((bounds.max - bounds.min).length() * 0.5).max(0.65);
    let direction = Vec3::new(1.45, 1.12, 1.85).normalize();
    (target + direction * (radius * 3.1), target)
}

fn look_at(position: Vec3, target: Vec3) -> Quat {
    let forward = (target - position).normalize_or_zero();
    if forward.length_squared() < 1.0e-10 {
        return Quat::IDENTITY;
    }
    let mut right = forward.cross(Vec3::Y).normalize_or_zero();
    if right.length_squared() < 1.0e-10 {
        right = forward.cross(Vec3::X).normalize_or_zero();
    }
    let up = right.cross(forward).normalize_or_zero();
    Quat::from_mat3(&Mat3::from_cols(right, up, -forward)).normalize()
}

fn asset_url(
    uri: &str,
    kind: AssetKind,
    options: &X3dExportOptions,
    resolver: Option<&dyn AssetResolver>,
) -> Result<String> {
    let mime = asset_mime(uri, kind)
        .ok_or_else(|| BridgeError::asset(uri, "unsupported asset extension for X3D InlineGeometry/ImageTexture"))?;
    if uri.starts_with("data:") {
        if uri.len() > options.max_embedded_asset_bytes {
            return Err(BridgeError::asset(
                uri,
                format!("data URL exceeds the embed budget of {} bytes", options.max_embedded_asset_bytes),
            ));
        }
        return Ok(uri.to_owned());
    }
    if options.asset_mode == AssetMode::Reference {
        return Ok(uri.to_owned());
    }
    let resolver = resolver.ok_or_else(|| BridgeError::asset(uri, "InlineData mode requires an AssetResolver"))?;
    let bytes = resolver.read(uri)?;
    if bytes.len() > options.max_embedded_asset_bytes {
        return Err(BridgeError::asset(
            uri,
            format!("{} bytes exceeds the embed budget of {}", bytes.len(), options.max_embedded_asset_bytes),
        ));
    }
    Ok(format!("data:{mime};base64,{}", base64_encode(&bytes)))
}

#[derive(Clone, Copy)]
enum AssetKind {
    Mesh,
    Texture,
}

fn asset_mime(uri: &str, kind: AssetKind) -> Option<&'static str> {
    let lower = uri.to_ascii_lowercase();
    if lower.starts_with("data:model/obj;") {
        return matches!(kind, AssetKind::Mesh).then_some("model/obj");
    }
    if lower.starts_with("data:model/stl;") {
        return matches!(kind, AssetKind::Mesh).then_some("model/stl");
    }
    if lower.starts_with("data:model/ply;") {
        return matches!(kind, AssetKind::Mesh).then_some("model/ply");
    }
    if lower.starts_with("data:model/gltf-binary;") {
        return matches!(kind, AssetKind::Mesh).then_some("model/gltf-binary");
    }
    if lower.starts_with("data:image/png;") {
        return matches!(kind, AssetKind::Texture).then_some("image/png");
    }
    if lower.starts_with("data:image/jpeg;") {
        return matches!(kind, AssetKind::Texture).then_some("image/jpeg");
    }
    if lower.starts_with("data:image/gif;") {
        return matches!(kind, AssetKind::Texture).then_some("image/gif");
    }
    let path = lower.split(['?', '#']).next().unwrap_or(&lower);
    match (kind, path.rsplit_once('.').map(|(_, ext)| ext)) {
        (AssetKind::Mesh, Some("obj")) => Some("model/obj"),
        (AssetKind::Mesh, Some("stl")) => Some("model/stl"),
        (AssetKind::Mesh, Some("ply")) => Some("model/ply"),
        (AssetKind::Mesh, Some("glb")) => Some("model/gltf-binary"),
        (AssetKind::Texture, Some("png")) => Some("image/png"),
        (AssetKind::Texture, Some("jpg" | "jpeg")) => Some("image/jpeg"),
        (AssetKind::Texture, Some("gif")) => Some("image/gif"),
        _ => None,
    }
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut output = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let a = u32::from(chunk[0]);
        let b = chunk.get(1).copied().map_or(0, u32::from);
        let c = chunk.get(2).copied().map_or(0, u32::from);
        let block = (a << 16) | (b << 8) | c;
        output.push(char::from(TABLE[((block >> 18) & 0x3f) as usize]));
        output.push(char::from(TABLE[((block >> 12) & 0x3f) as usize]));
        output.push(if chunk.len() > 1 { char::from(TABLE[((block >> 6) & 0x3f) as usize]) } else { '=' });
        output.push(if chunk.len() > 2 { char::from(TABLE[(block & 0x3f) as usize]) } else { '=' });
    }
    output
}

fn validate_surface(name: &str, surface: SurfaceStyle) -> Result<()> {
    validate_color(name, surface.base_color)?;
    if !surface.emissive.is_finite() || surface.emissive.min_element() < 0.0 {
        return Err(BridgeError::model("/x3d/style", format!("{name} emissive color must be finite and nonnegative")));
    }
    if !surface.metallic.is_finite() || !(0.0..=1.0).contains(&surface.metallic) {
        return Err(BridgeError::model("/x3d/style", format!("{name} metallic must be in 0..=1")));
    }
    if !surface.roughness.is_finite() || !(0.0..=1.0).contains(&surface.roughness) {
        return Err(BridgeError::model("/x3d/style", format!("{name} roughness must be in 0..=1")));
    }
    Ok(())
}

fn validate_color(name: &str, color: Vec3) -> Result<()> {
    if !color.is_finite() || color.min_element() < 0.0 || color.max_element() > 1.0 {
        return Err(BridgeError::model("/x3d/style", format!("{name} must be a finite RGB color in 0..=1")));
    }
    Ok(())
}

fn validate_light(name: &str, light: StudioLight) -> Result<()> {
    validate_color(name, light.color)?;
    if !light.direction.is_finite() || light.direction.length_squared() < 1.0e-12 {
        return Err(BridgeError::model("/x3d/style", format!("{name} direction must be finite and non-zero")));
    }
    if !light.intensity.is_finite() || light.intensity < 0.0 {
        return Err(BridgeError::model("/x3d/style", format!("{name} intensity must be finite and nonnegative")));
    }
    if !light.ambient_intensity.is_finite() || !(0.0..=1.0).contains(&light.ambient_intensity) {
        return Err(BridgeError::model("/x3d/style", format!("{name} ambient intensity must be in 0..=1")));
    }
    Ok(())
}

/// DEF of a link's Transform.
pub fn link_def(name: &str) -> String {
    def_token("RB_LINK_", name)
}

/// DEF of a movable joint's motion Transform (the live binding).
pub fn joint_motion_def(name: &str) -> String {
    def_token("RB_MOTION_", name)
}

/// DEF of a joint's standard-node actuator relay (`set_fraction` 0..1 over its range).
pub fn drive_def(name: &str) -> String {
    def_token("RB_DRIVE_", name)
}

/// `prefix` + the name's bytes in hex: a valid, collision-free X3D DEF for any name.
pub fn def_token(prefix: &str, value: &str) -> String {
    let mut result = String::from(prefix);
    for byte in value.as_bytes() {
        result.push_str(&format!("{byte:02X}"));
    }
    result
}

fn stable_hash(value: &str) -> u64 {
    value.as_bytes().iter().fold(0xcbf29ce484222325, |hash, byte| (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3))
}

fn rotation(quaternion: Quat) -> String {
    let q = quaternion.normalize();
    let w = q.w.clamp(-1.0, 1.0);
    let angle = 2.0 * w.acos();
    let sine = (1.0 - w * w).max(0.0).sqrt();
    let axis = if sine < 1.0e-6 { Vec3::Z } else { Vec3::new(q.x, q.y, q.z) / sine };
    format!("{} {} {} {}", f(axis.x), f(axis.y), f(axis.z), f(angle))
}

fn vec3(value: Vec3) -> String {
    format!("{} {} {}", f(value.x), f(value.y), f(value.z))
}

fn f(value: f32) -> String {
    if value.abs() < 1.0e-7 { "0".into() } else { format!("{value:.7}") }
}

fn xml_single_attr(value: &str) -> String {
    value.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('\'', "&apos;")
}

fn x3d_mfstring(value: &str) -> String {
    let escaped = value.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n").replace('\r', "\\r");
    format!("\"{escaped}\"")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_angle_round_trips_rotation() {
        let q = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 1.2);
        let text = rotation(q);
        let values: Vec<f32> = text.split_whitespace().map(|value| value.parse().unwrap()).collect();
        let axis = Vec3::new(values[0], values[1], values[2]);
        let rebuilt = Quat::from_axis_angle(axis, values[3]);
        assert!(q.abs_diff_eq(rebuilt, 1.0e-5));
    }

    #[test]
    fn base64_encoder_pads_final_chunk() {
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
    }

    #[test]
    fn urdf_z_up_basis_maps_vertical_to_x3d_y() {
        let mapped = CoordinateFrame::UrdfZUpToX3dYUp.matrix().transform_vector3(Vec3::Z);
        assert!(mapped.abs_diff_eq(Vec3::Y, 1.0e-6));
    }

    #[test]
    fn x3d_mfstring_escapes_quote_and_backslash() {
        assert_eq!(x3d_mfstring("arm\"A\\B"), "\"arm\\\"A\\\\B\"");
    }
}
