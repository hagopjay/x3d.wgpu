//! The ECMAScript demo scene, run the way `x3d-view render --time` runs it (no GPU needed).
#![cfg(feature = "ecmascript")]

use std::path::PathBuf;

use x3d_render::scripts::Scripts;
use x3d_scene::runtime::{AnimNode, Local, Target};

fn translation(scene: &x3d_scene::Scene, def: &str) -> glam::Vec3 {
    let Some(AnimNode::Target(Target::Transform { nodes, .. })) = scene.anim_node(def) else { panic!("{def}") };
    let Local::Trs(t) = scene.nodes[nodes[0] as usize].local else { panic!() };
    t.translation
}

#[test]
fn the_orrery_script_places_the_planets() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../scenes/19_ecmascript.x3d");
    let mut scene = x3d_scene::load(&path).unwrap();
    assert!(scene.report.is_lossless(), "{}", scene.report);
    let mut scripts = Scripts::new(&scene, path.parent());
    scripts.advance(&mut scene, 0.0);
    let radius = |s: &x3d_scene::Scene, d: &str| translation(s, d).length();
    // initialize() put every planet on its orbit.
    for (def, r) in [("P0", 1.8), ("P1", 3.0), ("P2", 4.3), ("P3", 6.0)] {
        assert!((radius(&scene, def) - r).abs() < 1e-3, "{def}: {}", radius(&scene, def));
    }
    let before = translation(&scene, "P0");
    scripts.advance_to(&mut scene, 3.0);
    assert!(translation(&scene, "P0").distance(before) > 0.5, "P0 moved");
    assert!((radius(&scene, "P0") - 1.8).abs() < 1e-3);
    assert!(scripts.log().is_empty(), "{:?}", scripts.log());
}
