//! Run a scene's rigid bodies and print, as JSON, each collection's MuJoCo model and every body's motion.
//! `tools/mujoco_check.py` runs the same model in MuJoCo and compares.
//!
//!     cargo run --release -p x3d-physics --example trajectory -- scene.x3d SECONDS

use std::fmt::Write as _;

use x3d_physics::Physics;
use x3d_scene::physics::{Body, Motion};

/// Every this many steps, one line of motion.
const EVERY: u32 = 3;

fn quoted(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out + "\""
}

fn row(b: &Body) -> String {
    let Motion { position: p, orientation: q, linear_velocity: v, angular_velocity: w } = b.now;
    format!("{:?}", [p.x, p.y, p.z, q.w, q.x, q.y, q.z, v.x, v.y, v.z, w.x, w.y, w.z])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (Some(path), Some(seconds)) = (args.next(), args.next()) else {
        return Err("usage: trajectory SCENE.x3d SECONDS".into());
    };
    let mut scene = x3d_scene::load(&path)?;
    let mut physics = Physics::new(&scene);
    let mut out = String::from("{\"models\": [");
    for (i, c) in scene.physics.iter().enumerate() {
        let names: Vec<_> =
            c.bodies.iter().enumerate().map(|(i, b)| b.def.clone().unwrap_or(format!("body{i}"))).collect();
        let comma = if i > 0 { ", " } else { "" };
        write!(out, "{comma}{{\"bodies\": {names:?}, \"mjcf\": {}}}", quoted(&x3d_physics::mjcf(c)))?;
    }
    out.push_str("], \"motion\": [");
    let steps = (seconds.parse::<f64>()? / x3d_physics::DT).round() as u32;
    for (n, step) in (0..=steps).step_by(EVERY as usize).enumerate() {
        let t = f64::from(step) * x3d_physics::DT;
        physics.step_to(&mut scene, t);
        let bodies = |c: &x3d_scene::physics::BodyCollection| c.bodies.iter().map(row).collect::<Vec<_>>().join(", ");
        let collections: Vec<_> = scene.physics.iter().map(|c| format!("[{}]", bodies(c))).collect();
        let comma = if n > 0 { ", " } else { "" };
        write!(out, "{comma}{{\"t\": {t}, \"collections\": [{}]}}", collections.join(", "))?;
    }
    println!("{out}]}}");
    Ok(())
}
