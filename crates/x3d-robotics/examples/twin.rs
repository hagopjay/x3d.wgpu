//! One URDF and a recording of its joints, carried through X3D and USD.
//!
//! ```sh
//! cargo run --release -p x3d-robotics --example twin -- robot.urdf joints.json OUT
//! ```
//!
//! `joints.json` is `{"names": [...], "stamp_ns": [...], "position": [[...], ...]}`, as a ROS 2 bag's
//! `sensor_msgs/msg/JointState` messages give it. Writes, into OUT:
//! - `robot.x3d`: the X3D description, with its live joint handles;
//! - `robot.usda`: the same robot as a UsdPhysics articulation, posed as in the first message;
//! - `roundtrip.urdf`: the URDF written back from the X3D alone;
//! - `frames.json`: for each message, every link's frame (x y z, w x y z) from a model read back out of the
//!   X3D, with the messages taken in by the ROS 2 adapter.

use std::{fs, path::Path};

use serde_json::{Value, json};
use x3d_robotics::{
    FileAssetResolver, JointState, JointStateAdapter, Pose, RobotModel, X3dExportOptions, usd::UsdExportOptions,
};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().into_iter().flatten().filter_map(Value::as_f64).collect()
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [urdf, joints, out] = args.as_slice() else {
        return Err("usage: twin ROBOT.urdf JOINTS.json OUT".into());
    };
    let out = Path::new(out);
    fs::create_dir_all(out)?;
    let model = RobotModel::parse(&fs::read_to_string(urdf)?)?;
    let resolver = FileAssetResolver::new(Path::new(urdf).parent().unwrap_or(Path::new(".")));

    let recording: Value = serde_json::from_str(&fs::read_to_string(joints)?)?;
    let names: Vec<String> =
        recording["names"].as_array().into_iter().flatten().filter_map(|n| n.as_str().map(str::to_owned)).collect();
    let stamps: Vec<i64> = recording["stamp_ns"].as_array().into_iter().flatten().filter_map(Value::as_i64).collect();
    let rows: Vec<Vec<f64>> = recording["position"].as_array().into_iter().flatten().map(numbers).collect();
    if rows.is_empty() || rows.len() != stamps.len() || rows.iter().any(|r| r.len() != names.len()) {
        return Err("the recording's names, stamps and positions do not match".into());
    }

    let first = Pose::new(names.iter().cloned().zip(rows[0].iter().copied()));
    let x3d = model.to_x3d(&first, &X3dExportOptions::default())?;
    fs::write(out.join("robot.x3d"), &x3d)?;
    let options = UsdExportOptions { fix_base: false, ..Default::default() };
    let zero = Pose::new(names.iter().map(|n| (n.clone(), 0.0)));
    fs::write(out.join("robot.usda"), model.to_usda(&zero, &options, Some(&resolver))?)?;
    fs::write(out.join("posed.usda"), model.to_usda(&first, &options, Some(&resolver))?)?;
    let read_back = RobotModel::from_x3d(&x3d)?;
    fs::write(out.join("roundtrip.urdf"), read_back.to_urdf())?;

    let mut adapter = JointStateAdapter::default();
    let mut frames = Vec::with_capacity(rows.len());
    for (stamp_ns, position) in stamps.into_iter().zip(rows) {
        let message = JointState { stamp_ns, name: names.clone(), position, ..Default::default() };
        adapter.ingest(message, &read_back)?;
        let pose = &adapter.latest().ok_or("the adapter kept no message")?.pose;
        let row: Vec<Value> = read_back
            .forward(pose)?
            .into_iter()
            .map(|(link, t)| {
                let (p, q) = (t.translation, t.rotation);
                json!([link, [p.x, p.y, p.z, q.w, q.x, q.y, q.z]])
            })
            .collect();
        frames.push(Value::from(row));
    }
    let report = json!({
        "links": model.links().len(),
        "joints": model.joints().len(),
        "same_after_x3d": read_back == model,
        "same_after_urdf": RobotModel::parse(&read_back.to_urdf())? == model,
        "messages": frames.len(),
    });
    println!("{report}");
    fs::write(out.join("frames.json"), json!({"report": report, "frames": frames}).to_string())?;
    Ok(())
}
