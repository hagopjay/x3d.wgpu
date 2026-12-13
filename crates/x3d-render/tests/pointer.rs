//! The pointer path end to end: a window pixel → the camera's ray → picking → a sensor → ROUTEs → the picture.

use glam::{Vec2, Vec3};
use x3d_render::headless::camera_for;
use x3d_render::{Gpu, Shot, render_scene};
use x3d_scene::pointer::PointerKind::{Down, Move, Up};
use x3d_scene::runtime::{AnimNode, Local, Target};

const SIZE: (u32, u32) = (480, 270);

fn scene() -> x3d_scene::Scene {
    x3d_scene::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes/14_pointer_sensors.x3d")).unwrap()
}

/// The window pixel (y down) where world point `p` appears.
fn pixel(cam: &x3d_render::OrbitCamera, p: Vec3) -> Vec2 {
    let (w, h) = (SIZE.0 as f32, SIZE.1 as f32);
    let ndc = (cam.projection(w / h) * cam.view()).project_point3(p);
    Vec2::new((ndc.x + 1.0) * 0.5 * w, (1.0 - ndc.y) * 0.5 * h)
}

fn translation(s: &x3d_scene::Scene, def: &str) -> Vec3 {
    let Some(AnimNode::Target(Target::Transform { nodes, .. })) = s.anim_node(def) else { panic!("{def}") };
    let Local::Trs(t) = s.nodes[nodes[0] as usize].local else { panic!() };
    t.translation
}

fn rotation(s: &x3d_scene::Scene, def: &str) -> glam::Quat {
    let Some(AnimNode::Target(Target::Transform { nodes, .. })) = s.anim_node(def) else { panic!("{def}") };
    let Local::Trs(t) = s.nodes[nodes[0] as usize].local else { panic!() };
    t.rotation
}

/// Press at `from`, drag to `to` (world points), release.
fn drag(s: &mut x3d_scene::Scene, cam: &x3d_render::OrbitCamera, from: Vec3, to: Vec3, t: f64) -> bool {
    let (w, h) = (SIZE.0 as f32, SIZE.1 as f32);
    let ray = |p: Vec3| {
        let px = pixel(cam, p);
        cam.pixel_ray(px.x, px.y, w, h)
    };
    let (o, d) = ray(from);
    let captured = s.pointer(o, d, Down, t).captured;
    for k in 1..=8 {
        let (o, d) = ray(from.lerp(to, k as f32 / 8.0));
        s.pointer(o, d, Move, t + 0.01 * f64::from(k));
    }
    let (o, d) = ray(to);
    s.pointer(o, d, Up, t + 0.1);
    captured
}

#[test]
fn clicks_and_drags_through_the_camera_reach_the_scene() {
    let mut s = scene();
    s.advance(0.0);
    let cam = camera_for(&s, None);
    assert!(s.lights.iter().all(|l| !l.on || l.intensity < 0.8), "the lamp starts off");

    // The button's red cap: its top is at y = 0.25 + 0.2 + 0.1.
    let cap = Vec3::new(-3.6, 0.55, 0.8);
    assert!(drag(&mut s, &cam, cap, cap, 1.0), "the click lands on the switch");
    assert!(s.lights.iter().any(|l| l.on && (l.intensity - 0.9).abs() < 1e-6), "TouchSensor → BooleanToggle → lamp on");

    // The puck: drag it 1 m right along the rail (and up, which the line constraint ignores).
    let puck = Vec3::new(-1.2, 0.5, 0.8);
    assert!(drag(&mut s, &cam, puck, puck + Vec3::new(1.0, 0.3, 0.0), 2.0));
    let t = translation(&s, "Puck");
    assert!((t.x - 1.0).abs() < 0.05 && t.y == 0.0 && t.z.abs() < 1e-6, "slid along x only: {t}");

    // Past the end of the rail: clamped at maxPosition.x = 1.2.
    let puck = Vec3::new(-1.2 + t.x, 0.5, 0.8);
    drag(&mut s, &cam, puck, puck + Vec3::new(3.0, 0.0, 0.0), 3.0);
    assert!((translation(&s, "Puck").x - 1.2).abs() < 1e-5, "{}", translation(&s, "Puck"));

    // The dial (seen from the side: cylinder mode) and the globe turn.
    let dial = Vec3::new(1.6, 0.45, 1.2);
    assert!(drag(&mut s, &cam, dial, dial + Vec3::new(0.5, 0.0, 0.0), 5.0));
    let (axis, angle) = rotation(&s, "Dial").to_axis_angle();
    assert!(angle > 0.3 && (axis - Vec3::Y).length() < 1e-3, "{axis} {angle}");
    let globe = Vec3::new(3.6, 1.1, 1.1);
    assert!(drag(&mut s, &cam, globe, globe + Vec3::new(-0.4, 0.3, 0.0), 6.0));
    assert!(rotation(&s, "Globe").to_axis_angle().1 > 0.3);

    // Empty space: nothing captures, so a host orbits instead.
    let sky = Vec3::new(0.0, 6.0, -10.0);
    assert!(!drag(&mut s, &cam, sky, sky, 4.0));

    let Some(gpu) = gpu() else { return };
    let before = render_scene(&gpu, &scene(), &shot()).unwrap();
    let after = render_scene(&gpu, &s, &shot()).unwrap();
    if let Some(dir) = std::env::var_os("X3D_SAVE_POINTER") {
        before.save(std::path::Path::new(&dir).join("pointer-before.png")).unwrap();
        after.save(std::path::Path::new(&dir).join("pointer-after.png")).unwrap();
    }
    let luma =
        |i: &image::RgbaImage| i.pixels().map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2])).sum::<u64>();
    assert!(luma(&after) > luma(&before) * 11 / 10, "the lamp lights the desk");
    x3d_render::validation::assert_clean("pointer");
}

fn shot() -> Shot {
    Shot { size: SIZE, msaa: 1, ..Default::default() }
}

fn gpu() -> Option<Gpu> {
    x3d_render::validation::install("warn");
    match Gpu::headless(x3d_render::Backend::Auto) {
        Ok(g) => Some(g),
        Err(e) if std::env::var_os("X3D_REQUIRE_GPU").is_some() => {
            panic!("X3D_REQUIRE_GPU is set but there is no adapter: {e}")
        }
        Err(e) => {
            eprintln!("SKIPPED (no adapter): {e}");
            None
        }
    }
}
