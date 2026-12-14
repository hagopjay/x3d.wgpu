use std::f64::consts::FRAC_PI_2;

use glam::Vec3;
use x3d_robotics::{
    AssetMode, JointState, JointStateAdapter, JointStateConfig, MemoryAssetResolver, Pose, RobotModel, RobotStyle,
    StaleMessagePolicy, X3dExportOptions,
};

const ARM_URDF: &str = r#"
<robot name="test_arm">
  <link name="base">
    <visual><geometry><box size="0.2 0.2 0.2"/></geometry></visual>
  </link>
  <link name="upper_arm">
    <visual><origin xyz="0 0 0.5"/><geometry><box size="0.1 0.1 1.0"/></geometry></visual>
  </link>
  <link name="tool">
    <visual><geometry><sphere radius="0.08"/></geometry></visual>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="upper_arm"/>
    <origin xyz="0 0 1"/><axis xyz="0 1 0"/>
    <limit lower="-1.6" upper="1.6" effort="10" velocity="2"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper_arm"/><child link="tool"/>
    <origin xyz="0 0 1"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="5" velocity="3"/>
  </joint>
</robot>
"#;

fn minimal_options() -> X3dExportOptions {
    X3dExportOptions { style: RobotStyle::minimal(), actuators: false, ..X3dExportOptions::default() }
}

#[test]
fn parses_tree_and_composes_urdf_joint_frames() {
    let model = RobotModel::parse(ARM_URDF).unwrap();
    assert_eq!(model.name(), "test_arm");
    assert_eq!(model.root(), "base");
    assert_eq!(model.links().len(), 3);

    let pose = Pose::new([("shoulder".to_owned(), FRAC_PI_2), ("elbow".to_owned(), 0.0)]);
    let links = model.forward(&pose).unwrap();
    assert!(links["upper_arm"].translation.abs_diff_eq(Vec3::new(0.0, 0.0, 1.0), 1.0e-5));
    assert!(links["tool"].translation.abs_diff_eq(Vec3::new(1.0, 0.0, 1.0), 1.0e-5));
}

#[test]
fn mimic_joint_values_are_derived_and_limits_are_enforced() {
    let urdf = r#"
    <robot name="mimic">
      <link name="base"/><link name="driver_link"/><link name="follower_link"/>
      <joint name="driver" type="revolute">
        <parent link="base"/><child link="driver_link"/><axis xyz="0 0 1"/>
        <limit lower="-1" upper="1"/>
      </joint>
      <joint name="follower" type="revolute">
        <parent link="driver_link"/><child link="follower_link"/><axis xyz="0 0 1"/>
        <mimic joint="driver" multiplier="-2" offset="0.1"/>
      </joint>
    </robot>
    "#;
    let model = RobotModel::parse(urdf).unwrap();
    let pose = Pose::default().with_position("driver", 0.3);
    let resolved = model.resolve_joint_positions(&pose, Default::default()).unwrap();
    assert!((resolved["follower"] + 0.5).abs() < 1.0e-12);

    let out_of_range = Pose::default().with_position("driver", 1.1);
    assert!(model.forward(&out_of_range).is_err());
}

#[test]
fn joint_state_partial_updates_hold_previous_values_and_reject_stale_samples() {
    let model = RobotModel::parse(ARM_URDF).unwrap();
    let mut adapter = JointStateAdapter::default();
    adapter
        .ingest(
            JointState {
                stamp_ns: 100,
                name: vec!["shoulder".into(), "elbow".into()],
                position: vec![0.4, -0.2],
                ..JointState::default()
            },
            &model,
        )
        .unwrap();
    adapter
        .ingest(
            JointState { stamp_ns: 200, name: vec!["shoulder".into()], position: vec![0.6], ..JointState::default() },
            &model,
        )
        .unwrap();
    let latest = adapter.latest().unwrap();
    assert_eq!(latest.pose.positions["shoulder"], 0.6);
    assert_eq!(latest.pose.positions["elbow"], -0.2);

    let stale = adapter
        .ingest(
            JointState { stamp_ns: 150, name: vec!["shoulder".into()], position: vec![0.8], ..JointState::default() },
            &model,
        )
        .unwrap();
    assert!(stale.stale);
    assert_eq!(adapter.latest().unwrap().pose.positions["shoulder"], 0.6);

    let before = adapter.latest().unwrap().clone();
    let malformed = JointState {
        stamp_ns: 250,
        name: vec!["shoulder".into(), "elbow".into()],
        position: vec![0.1],
        ..JointState::default()
    };
    assert!(adapter.ingest(malformed, &model).is_err());
    assert_eq!(adapter.latest().unwrap(), &before);
}

#[test]
fn adapter_can_reject_stale_samples_explicitly() {
    let model = RobotModel::parse(ARM_URDF).unwrap();
    let mut adapter = JointStateAdapter::new(JointStateConfig {
        stale_messages: StaleMessagePolicy::Reject,
        ..JointStateConfig::default()
    });
    adapter
        .ingest(
            JointState { stamp_ns: 20, name: vec!["shoulder".into()], position: vec![0.1], ..JointState::default() },
            &model,
        )
        .unwrap();
    let result = adapter.ingest(
        JointState { stamp_ns: 10, name: vec!["shoulder".into()], position: vec![0.2], ..JointState::default() },
        &model,
    );
    assert!(result.is_err());
    assert_eq!(adapter.latest().unwrap().pose.positions["shoulder"], 0.1);
}

#[test]
fn x3d_live_scene_updates_existing_transform_nodes_without_placeholder_routes() {
    let model = RobotModel::parse(ARM_URDF).unwrap();
    let options = minimal_options();
    let xml = model.to_x3d(&model.home_pose(), &options).unwrap();
    assert!(xml.contains("<PhysicalMaterial"));
    assert!(xml.contains("<Box size='0.2000000 0.2000000 0.2000000'"));
    assert!(!xml.contains("RB_RUNTIME_DRIVER"));
    assert!(!xml.contains("<ROUTE"));

    let mut live = model.instantiate(options).unwrap();
    assert_eq!(live.scene().draws.len(), 3);
    let before: Vec<_> = live.scene().draws.iter().map(|draw| draw.transform).collect();
    live.set_pose(&Pose::default().with_position("shoulder", 0.7)).unwrap();
    let after: Vec<_> = live.scene().draws.iter().map(|draw| draw.transform).collect();
    assert!(before.iter().zip(after.iter()).any(|(a, b)| !a.abs_diff_eq(*b, 1.0e-5)));
}

#[test]
fn mesh_assets_embed_as_data_urls_through_the_resolver() {
    let urdf = r#"
    <robot name="asset_robot">
      <link name="base"><visual><geometry><mesh filename="meshes/tool.obj"/></geometry></visual></link>
    </robot>
    "#;
    let model = RobotModel::parse(urdf).unwrap();
    let resolver =
        MemoryAssetResolver::default().with_asset("meshes/tool.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n".to_vec());
    let options = X3dExportOptions {
        asset_mode: AssetMode::InlineData,
        style: RobotStyle::minimal(),
        ..X3dExportOptions::default()
    };
    let xml = model.to_x3d_with_assets(&model.home_pose(), &options, &resolver).unwrap();
    assert!(xml.contains("data:model/obj;base64,"));
    assert!(model.instantiate_with_assets(options, &resolver).is_ok());
}

#[test]
fn disconnected_kinematic_graph_is_rejected() {
    let result = RobotModel::parse("<robot name='broken'><link name='a'/><link name='b'/></robot>");
    assert!(result.is_err());
}

#[test]
fn limit_tolerance_clamps_noise_at_a_hard_stop_but_still_rejects_garbage() {
    let model = RobotModel::parse(ARM_URDF).unwrap();
    let msg = |stamp, value: f64| JointState {
        stamp_ns: stamp,
        name: vec!["elbow".into()],
        position: vec![value],
        ..JointState::default()
    };
    // Strict default: a reading 0.2 mrad past the stop is refused.
    let mut strict = JointStateAdapter::default();
    assert!(strict.ingest(msg(1, 2.0002), &model).is_err());
    // With a 1 mrad band it is clamped onto the stop and reported…
    let mut tolerant =
        JointStateAdapter::new(JointStateConfig { limit_tolerance: 1.0e-3, ..JointStateConfig::default() });
    let report = tolerant.ingest(msg(1, 2.0002), &model).unwrap();
    assert_eq!(report.clamped, vec!["elbow".to_owned()]);
    assert_eq!(tolerant.latest().unwrap().pose.positions["elbow"], 2.0);
    // …while a wild value is still rejected and the held pose is untouched.
    assert!(tolerant.ingest(msg(2, 2.4), &model).is_err());
    assert_eq!(tolerant.latest().unwrap().pose.positions["elbow"], 2.0);
}

#[test]
fn file_resolver_stays_inside_its_roots_unless_trusted() {
    use x3d_robotics::{AssetResolver, FileAssetResolver};
    let dir = std::env::temp_dir().join(format!("x3d-robotics-confine-{}", std::process::id()));
    let base = dir.join("robot");
    std::fs::create_dir_all(base.join("meshes")).unwrap();
    std::fs::write(base.join("meshes/ok.stl"), b"solid ok").unwrap();
    std::fs::write(dir.join("secret.png"), b"not yours").unwrap();
    let resolver = FileAssetResolver::new(&base);
    assert!(resolver.read("meshes/ok.stl").is_ok());
    assert!(resolver.read("../secret.png").is_err(), "`..` out of the base");
    let absolute = dir.join("secret.png").display().to_string();
    assert!(resolver.read(&absolute).is_err(), "absolute path");
    assert!(resolver.read(&format!("file://{absolute}")).is_err(), "file:// URI");
    assert!(FileAssetResolver::new(&base).allow_any_path(true).read(&absolute).is_ok(), "trusted opt-in");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn overlong_mimic_chains_are_refused_at_parse_time() {
    let mut urdf = String::from("<robot name='chain'><link name='l0'/>");
    for i in 1..=80 {
        urdf.push_str(&format!("<link name='l{i}'/>"));
        let mimic = if i > 1 { format!("<mimic joint='j{}'/>", i - 1) } else { String::new() };
        urdf.push_str(&format!(
            "<joint name='j{i}' type='revolute'><parent link='l{}'/><child link='l{i}'/><axis xyz='0 0 1'/><limit lower='-1' upper='1'/>{mimic}</joint>",
            i - 1
        ));
    }
    urdf.push_str("</robot>");
    assert!(RobotModel::parse(&urdf).is_err());
}
