//! The X3D link itself: X3D carries the whole robot (URDF → X3D → URDF is exact),
//! and the X3D event graph poses the robot exactly as this crate's kinematics does.

use glam::{Mat4, Vec3};
use x3d_robotics::{
    CoordinateFrame, Pose, RobotModel, RobotStyle, X3dExportOptions,
    x3d::{drive_def, joint_motion_def},
};
use x3d_scene::runtime::Value;

const PANDA: &str = include_str!("fixtures/panda.urdf");

const RICH: &str = r#"<?xml version="1.0"?>
<robot name="rich &amp; strange">
  <material name="blue"><color rgba="0.1 0.2 0.9 1"/></material>
  <link name="base">
    <visual name="body"><origin xyz="0 0 0.1" rpy="0.3 -0.2 1.1"/><geometry><box size="0.3 0.2 0.2"/></geometry>
      <material name="blue"/></visual>
    <collision><geometry><cylinder radius="0.15" length="0.2"/></geometry></collision>
    <inertial><origin xyz="0.001 0 0.1" rpy="0 0 0.25"/><mass value="3.25"/>
      <inertia ixx="0.01" ixy="1e-6" ixz="-2e-7" iyy="0.02" iyz="0" izz="0.015"/></inertial>
    <sensor_hint kind="imu" rate="200"/>
  </link>
  <link name="arm 1"><visual><geometry><sphere radius="0.05"/></geometry></visual></link>
  <link name="slide"><visual><geometry><mesh filename="package://pkg/meshes/slide.stl" scale="0.001 0.001 0.001"/></geometry></visual></link>
  <link name="twin"/>
  <joint name="j/1" type="revolute">
    <parent link="base"/><child link="arm 1"/>
    <origin xyz="0 0 0.3333" rpy="1.5707963 0 -0.785398"/><axis xyz="0 0.6 0.8"/>
    <limit lower="-2.8973" upper="2.8973" effort="87" velocity="2.175"/>
    <safety_controller k_position="100.0" k_velocity="40.0" soft_lower_limit="-2.8" soft_upper_limit="2.8"/>
    <dynamics damping="0.003" friction="0.2" gear_ratio="120.0" motor_inertia="4.206399e-05"/>
    <calibration rising="0.1"/>
  </joint>
  <joint name="slide" type="prismatic">
    <parent link="arm 1"/><child link="slide"/><axis xyz="1 0 0"/>
    <limit lower="0" upper="0.04" effort="100" velocity="0.2"/>
  </joint>
  <joint name="twin" type="prismatic">
    <parent link="arm 1"/><child link="twin"/><origin rpy="0 0 3.141592653589793"/><axis xyz="1 0 0"/>
    <limit lower="0" upper="0.04" effort="100" velocity="0.2"/>
    <mimic joint="slide" multiplier="1" offset="0"/>
  </joint>
  <transmission name="t1"><type>transmission_interface/SimpleTransmission</type></transmission>
</robot>"#;

fn round_trip(urdf: &str) {
    let model = RobotModel::parse(urdf).unwrap();
    let x3d = model.to_x3d(&model.home_pose(), &X3dExportOptions::default()).unwrap();
    let from_x3d = RobotModel::from_x3d(&x3d).unwrap();
    assert_eq!(model, from_x3d, "URDF → X3D → model must be exact");
    let urdf_again = from_x3d.to_urdf();
    let from_urdf = RobotModel::parse(&urdf_again).unwrap();
    assert_eq!(model, from_urdf, "… → URDF → model must be exact");
    // And the cycle is a fixed point: a second pass writes the same X3D text.
    let x3d_again = from_urdf.to_x3d(&from_urdf.home_pose(), &X3dExportOptions::default()).unwrap();
    assert_eq!(x3d, x3d_again);
}

#[test]
fn rich_urdf_survives_x3d_and_back_exactly() {
    round_trip(RICH);
    let model = RobotModel::parse(RICH).unwrap();
    assert_eq!(model.extensions().len(), 1, "the <transmission> is carried");
    assert_eq!(model.link("base").unwrap().extensions.len(), 1, "the link's unknown <sensor_hint> is carried");
    let joint = model.joint("j/1").unwrap();
    assert_eq!(joint.extensions.len(), 1, "<calibration> is carried");
    assert_eq!(joint.dynamics.as_ref().unwrap().extra["gear_ratio"], "120.0");
    assert_eq!(joint.safety.as_ref().unwrap().k_velocity, Some(40.0));
}

#[test]
fn franka_panda_survives_x3d_and_back_exactly() {
    round_trip(PANDA);
    let model = RobotModel::parse(PANDA).unwrap();
    assert_eq!(model.actuated_joint_names().count(), 8, "7 arm joints + 1 finger (the other mimics it)");
}

#[test]
fn x3d_without_the_robot_schema_is_refused() {
    assert!(RobotModel::from_x3d("<X3D><Scene><Transform/></Scene></X3D>").is_err());
    let model = RobotModel::parse(RICH).unwrap();
    let x3d = model.to_x3d(&model.home_pose(), &X3dExportOptions::default()).unwrap();
    let future = x3d.replace(x3d_robotics::x3d::SCHEMA, "urn:x3d-robotics:99");
    assert!(RobotModel::from_x3d(&future).is_err());
}

/// World matrix of each movable joint's motion Transform: basis · FK(child link).
fn expected(model: &RobotModel, pose: &Pose) -> Vec<(String, Mat4)> {
    let fk = model.forward(pose).unwrap();
    let basis = CoordinateFrame::UrdfZUpToX3dYUp.matrix();
    model
        .joints()
        .iter()
        .filter(|j| j.kind.is_scalar())
        .map(|j| (joint_motion_def(&j.name), basis * fk[&j.child].matrix()))
        .collect()
}

fn world_of(scene: &x3d_scene::Scene, def: &str) -> Mat4 {
    let Some(x3d_scene::runtime::AnimNode::Target(x3d_scene::runtime::Target::Transform { nodes, .. })) =
        scene.anim_node(def)
    else {
        panic!("{def} has no live binding")
    };
    scene.nodes[nodes[0] as usize].world
}

/// A deterministic spread of poses across each joint's range.
fn poses(model: &RobotModel) -> Vec<(Pose, Vec<(String, f64)>)> {
    (0..12)
        .map(|k| {
            let mut pose = Pose::default();
            let mut fractions = Vec::new();
            for (i, joint) in model.joints().iter().filter(|j| j.kind.is_scalar() && j.mimic.is_none()).enumerate() {
                let f = (0.5 + 0.49 * ((f64::from(k) * 1.7 + i as f64 * 2.3).sin())).clamp(0.0, 1.0);
                let (lo, hi) = (joint.limit.lower.unwrap(), joint.limit.upper.unwrap());
                pose = pose.with_position(joint.name.clone(), lo + f * (hi - lo));
                fractions.push((joint.name.clone(), f));
            }
            (pose, fractions)
        })
        .collect()
}

#[test]
fn standard_x3d_actuators_pose_the_panda_exactly_as_the_kinematics() {
    let model = RobotModel::parse(PANDA).unwrap();
    let options = X3dExportOptions { style: RobotStyle::minimal(), ..X3dExportOptions::default() };
    let x3d = model.to_x3d(&model.home_pose(), &options).unwrap();
    let mut scene = x3d_scene::parse_str(&x3d).unwrap();
    let mut worst = 0.0_f32;
    for (step, (pose, fractions)) in poses(&model).into_iter().enumerate() {
        for (joint, f) in fractions {
            scene.inject(&drive_def(&joint), "set_fraction", Value::Float(f as f32), step as f64 * 0.1);
        }
        scene.update_worlds();
        for (def, want) in expected(&model, &pose) {
            let got = world_of(&scene, &def);
            let err = (got.w_axis.truncate() - want.w_axis.truncate()).length();
            let rot = (got.x_axis - want.x_axis).length() + (got.y_axis - want.y_axis).length();
            worst = worst.max(err).max(rot);
            assert!(err < 2.0e-5 && rot < 2.0e-5, "{def}: event graph and FK disagree by {err} m / {rot}");
        }
    }
    eprintln!("worst actuator residual {worst:e}");
}

#[test]
fn live_instance_set_pose_matches_the_kinematics_for_the_panda() {
    let model = RobotModel::parse(PANDA).unwrap();
    let options = X3dExportOptions {
        style: RobotStyle::minimal(),
        asset_mode: x3d_robotics::AssetMode::InlineData,
        collision_switch: false,
        ..X3dExportOptions::default()
    };
    // Tiny stand-in meshes: the test is about transforms, not triangles.
    let mut resolver = x3d_robotics::MemoryAssetResolver::default();
    for link in model.links().values() {
        for visual in &link.visuals {
            if let x3d_robotics::Geometry::Mesh { filename, .. } = &visual.geometry {
                resolver.insert(filename.clone(), tetra_glb_stand_in());
            }
        }
    }
    let mut live = model.instantiate_with_assets(options, &resolver).unwrap();
    for (pose, _) in poses(&model) {
        live.set_pose(&pose).unwrap();
        for (def, want) in expected(&model, &pose) {
            let got = world_of(live.scene(), &def);
            assert!((got.w_axis - want.w_axis).length() < 2.0e-5, "{def}");
        }
    }
    let _ = Vec3::ZERO;
}

/// The URDF names .glb files; an ASCII STL is accepted by sniffing only if named .stl,
/// so hand the resolver a minimal binary glTF instead.
fn tetra_glb_stand_in() -> Vec<u8> {
    // One triangle: positions only.
    let positions: [f32; 9] = [0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01, 0.0];
    let bin: Vec<u8> = positions.iter().flat_map(|v| v.to_le_bytes()).collect();
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{n}}}],"bufferViews":[{{"buffer":0,"byteLength":{n}}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[0.01,0.01,0]}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],"nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}],"scene":0}}"#,
        n = bin.len()
    );
    let mut json = json.into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total as u32).to_le_bytes());
    glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(&bin);
    glb
}

#[test]
fn x3d_input_meets_the_same_invariants_as_urdf() {
    let model = RobotModel::parse(RICH).unwrap();
    let x3d = model.to_x3d(&model.home_pose(), &X3dExportOptions::default()).unwrap();
    // Swap a joint's limits: URDF would refuse lower > upper, so must X3D.
    let swapped = x3d.replacen("name='lower' value='-2.8973'", "name='lower' value='9'", 1);
    assert_ne!(swapped, x3d);
    assert!(RobotModel::from_x3d(&swapped).is_err());
    // A non-unit axis.
    let axis = x3d.replacen("name='urdf.axis' value='0 0.6 0.8'", "name='urdf.axis' value='0 6 8'", 1);
    assert_ne!(axis, x3d);
    assert!(RobotModel::from_x3d(&axis).is_err());
    // Extension text that would splice extra elements into a regenerated URDF.
    let spliced =
        x3d.replacen("&lt;calibration rising=\\\"0.1\\\"/&gt;", "&lt;a/&gt;&lt;joint name=\\\"evil\\\"/&gt;", 1);
    assert_ne!(spliced, x3d, "fixture must contain the calibration extension");
    assert!(RobotModel::from_x3d(&spliced).is_err());
}

#[test]
fn usd_refuses_asset_paths_that_escape_their_literal() {
    let urdf = r#"<robot name="r"><link name="a"><visual><geometry><mesh filename="x.stl@ evil"/></geometry></visual></link></robot>"#;
    let model = RobotModel::parse(urdf).unwrap();
    let options =
        x3d_robotics::usd::UsdExportOptions { meshes: x3d_robotics::usd::UsdMeshes::Reference, ..Default::default() };
    assert!(model.to_usda(&model.home_pose(), &options, None).is_err());
}

#[test]
fn x3d_extensions_cannot_masquerade_as_urdf_structure() {
    let model = RobotModel::parse(RICH).unwrap();
    let x3d = model.to_x3d(&model.home_pose(), &X3dExportOptions::default()).unwrap();
    // A joint-level extension renamed to a tag the URDF reader interprets.
    let masquerade = x3d.replacen("&lt;calibration rising=\\\"0.1\\\"/&gt;", "&lt;limit lower=\\\"-9\\\"/&gt;", 1);
    assert_ne!(masquerade, x3d);
    assert!(RobotModel::from_x3d(&masquerade).is_err());
    // A robot-level extension declaring a link.
    let link = x3d.replacen("&lt;transmission", "&lt;link", 1);
    assert_ne!(link, x3d);
    assert!(RobotModel::from_x3d(&link).is_err());
    // Two joints with one name.
    let dup = x3d.replace("value='\"slide\"'", "value='\"twin\"'");
    assert!(RobotModel::from_x3d(&dup).is_err());
}
