//! The environmental-sensor demo scene, run the way `x3d-view render --time` runs it (no GPU needed).

use std::path::PathBuf;

use x3d_scene::runtime::{AnimNode, Behaviour};

fn active(scene: &x3d_scene::Scene, def: &str) -> bool {
    match scene.anim_node(def) {
        Some(AnimNode::Behaviour(Behaviour::Env(e))) => e.active,
        other => panic!("{def}: {other:?}"),
    }
}

#[test]
fn every_sensor_of_the_demo_fires_from_the_first_viewpoint() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../scenes/18_sensors.x3d");
    let mut scene = x3d_scene::load(&path).unwrap();
    assert!(scene.report.is_lossless(), "{}", scene.report);
    let cam = x3d_render::headless::camera_for(&scene, None);
    scene.set_viewer(cam.viewer(16.0 / 9.0));
    scene.advance(0.0);
    assert!(active(&scene, "Entrance") && active(&scene, "SignSeen"));
    assert!(!active(&scene, "Gate"), "the ball starts outside the glass box");
    scene.advance_to(1.0);
    assert!(active(&scene, "Gate"), "at 1 s the ball is in the middle");
    scene.advance_to(2.0);
    assert!(!active(&scene, "Gate"), "at 2 s it is at the far end");
}
