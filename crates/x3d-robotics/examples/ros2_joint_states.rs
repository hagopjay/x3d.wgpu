//! Minimal ROS 2 → URDF → live X3D-scene pump.
//!
//! Build and run from a sourced ROS 2 environment:
//! `cargo run -p x3d-robotics --features ros2-r2r --example ros2_joint_states -- robot.urdf /joint_states`
//!
//! This example intentionally leaves the window/event loop to its host. It
//! demonstrates the complete transport-to-scene update path; an application can
//! pass `instance.scene()` to its x3d-render renderer after each accepted update.

use std::{
    collections::BTreeSet,
    env,
    error::Error,
    path::{Path, PathBuf},
    time::Duration,
};

use x3d_robotics::{
    AssetMode, FileAssetResolver, Geometry, JointStateAdapter, R2rJointStateSource, RobotModel, X3dExportOptions,
};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let urdf_path = PathBuf::from(args.next().ok_or("usage: ros2_joint_states <robot.urdf> [topic]")?);
    let topic = args.next().unwrap_or_else(|| "/joint_states".to_owned());

    let model = RobotModel::from_path(&urdf_path)?;
    let mut resolver = FileAssetResolver::new(urdf_path.parent().unwrap_or(Path::new(".")));
    register_ament_assets(&model, &mut resolver);
    let options = X3dExportOptions { asset_mode: AssetMode::InlineData, ..X3dExportOptions::default() };
    let mut instance = model.instantiate_with_assets(options, &resolver)?;
    let mut adapter = JointStateAdapter::default();
    let mut source = R2rJointStateSource::new("x3d_robotics", "/", &topic)?;

    eprintln!(
        "Listening on {topic} for robot `{}` ({} links, {} scalar input joints). Press Ctrl-C to stop.",
        model.name(),
        model.links().len(),
        model.actuated_joint_names().count(),
    );

    loop {
        if let Some(sample) = source.poll_latest(Duration::from_millis(10)) {
            match adapter.ingest(sample, &model) {
                Ok(report) if !report.stale => {
                    instance.apply_joint_state(&adapter)?;
                    eprintln!(
                        "updated scene: {} positions accepted, {} unknown names, {} clamped",
                        report.accepted_positions,
                        report.ignored_unknown,
                        report.clamped.len(),
                    );
                }
                Ok(_) => {}
                Err(error) => eprintln!("ignored invalid JointState: {error}"),
            }
        }
    }
}

/// Resolve common ROS 2 install-tree layouts. Applications with another package
/// index can instead register package roots directly on `FileAssetResolver`.
fn register_ament_assets(model: &RobotModel, resolver: &mut FileAssetResolver) {
    let packages: BTreeSet<String> = model
        .links()
        .values()
        .flat_map(|link| link.visuals.iter())
        .flat_map(|visual| {
            let mesh = match &visual.geometry {
                Geometry::Mesh { filename, .. } => Some(filename.as_str()),
                _ => None,
            };
            mesh.into_iter().chain(visual.material.as_ref().and_then(|material| material.texture.as_deref()))
        })
        .filter_map(|uri| uri.strip_prefix("package://"))
        .filter_map(|rest| rest.split_once('/').map(|(package, _)| package.to_owned()))
        .collect();

    let Some(prefixes) = env::var_os("AMENT_PREFIX_PATH") else { return };
    for package in packages {
        for prefix in env::split_paths(&prefixes) {
            let root = prefix.join("share").join(&package);
            if root.is_dir() {
                resolver.add_package_root(package.clone(), root);
                break;
            }
        }
    }
}
