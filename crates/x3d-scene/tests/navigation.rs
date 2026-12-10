//! NavigationInfo WALK and FLY: walls stop the viewer, the ground carries it, steps are climbed.

use glam::Vec3;
use x3d_scene::navigate::{Mode, Steer, Walker};

/// A floor at y = 0 (20 × 20), a wall at z = −5, a 0.5 m step at x 2…4, a 2 m block at x −4…−2.
fn yard(nav: &str) -> x3d_scene::Scene {
    x3d_scene::parse_str(&format!(
        "<X3D><Scene>{nav}
           <Transform translation='0 -0.5 0'><Shape><Box size='20 1 20'/></Shape></Transform>
           <Transform translation='0 1 -5'><Shape><Box size='20 2 0.2'/></Shape></Transform>
           <Transform translation='3 0.25 0'><Shape><Box size='2 0.5 20'/></Shape></Transform>
           <Transform translation='-3 1 0'><Shape><Box size='2 2 20'/></Shape></Transform>
         </Scene></X3D>"
    ))
    .unwrap()
}

const AHEAD: Steer = Steer { forward: 1.0, right: 0.0, up: 0.0, turn: 0.0 };

fn walk(s: &x3d_scene::Scene, w: &mut Walker, steer: Steer, seconds: f32) {
    for _ in 0..(seconds * 60.0) as usize {
        w.step(s, steer, 1.0 / 60.0);
    }
}

#[test]
fn navigation_info_sets_the_mode_speed_and_avatar() {
    let s = yard("<NavigationInfo type='\"WALK\" \"ANY\"' speed='3' avatarSize='0.4 1.8 0.5'/>");
    assert_eq!(s.navigation.mode(), Mode::Walk);
    assert_eq!(s.navigation.speed, 3.0);
    assert_eq!(s.navigation.avatar, [0.4, 1.8, 0.5]);
    assert_eq!(yard("").navigation.mode(), Mode::Examine);
}

#[test]
fn a_walker_stops_its_radius_short_of_a_wall() {
    let s = yard("<NavigationInfo type='\"WALK\"' speed='2'/>");
    let mut w = Walker::new(Vec3::new(0.0, 1.6, 0.0), Vec3::NEG_Z, Mode::Walk);
    walk(&s, &mut w, AHEAD, 1.0);
    assert!((w.eye.z + 2.0).abs() < 1e-3, "2 m in a second: {}", w.eye);
    walk(&s, &mut w, AHEAD, 3.0);
    // The wall's face is at z = −4.9; the avatar's radius is 0.25.
    assert!((w.eye.z + 4.65).abs() < 1e-3, "stopped at the wall: {}", w.eye);
    assert!((w.eye.y - 1.6).abs() < 1e-4);
}

#[test]
fn a_walker_slides_along_a_wall_it_meets_at_an_angle() {
    let s = yard("<NavigationInfo type='\"WALK\"' speed='2'/>");
    let mut w = Walker::new(Vec3::new(0.0, 1.6, -4.5), Vec3::new(1.0, 0.0, -1.0), Mode::Walk);
    let x0 = w.eye.x;
    walk(&s, &mut w, AHEAD, 0.5);
    assert!(w.eye.x > x0 + 0.5, "slid sideways: {}", w.eye);
    assert!(w.eye.z > -4.9 + 0.25 - 1e-3, "never into the wall: {}", w.eye);
}

#[test]
fn a_walker_climbs_a_low_step_but_not_a_high_block() {
    let s = yard("<NavigationInfo type='\"WALK\"' speed='2'/>");
    // East onto the 0.5 m step (climb 0.75): the eye rises with it.
    let mut w = Walker::new(Vec3::new(0.0, 1.6, 0.0), Vec3::X, Mode::Walk);
    walk(&s, &mut w, AHEAD, 1.5);
    assert!(w.eye.x > 2.5 && (w.eye.y - 2.1).abs() < 1e-3, "on the step: {}", w.eye);
    // West into the 2 m block: stopped at its face (x = −2) plus the radius.
    let mut w = Walker::new(Vec3::new(0.0, 1.6, 0.0), Vec3::NEG_X, Mode::Walk);
    walk(&s, &mut w, AHEAD, 2.0);
    assert!((w.eye.x + 1.75).abs() < 1e-3 && (w.eye.y - 1.6).abs() < 1e-4, "blocked: {}", w.eye);
}

#[test]
fn a_walker_falls_off_a_ledge_under_gravity() {
    let s = yard("<NavigationInfo type='\"WALK\"'/>");
    let mut w = Walker::new(Vec3::new(3.0, 2.1, 0.0), Vec3::X, Mode::Walk);
    walk(&s, &mut w, Steer::default(), 0.1);
    assert!((w.eye.y - 2.1).abs() < 1e-4, "standing on the step");
    walk(&s, &mut w, AHEAD, 1.2);
    // Off the step at x = 4; 0.5 m falls in about 0.32 s.
    walk(&s, &mut w, Steer::default(), 0.5);
    assert!(w.eye.x > 4.0 && (w.eye.y - 1.6).abs() < 1e-4, "landed: {}", w.eye);
}

#[test]
fn a_flyer_keeps_its_height_and_goes_where_it_looks() {
    let s = yard("<NavigationInfo type='\"FLY\"' speed='1'/>");
    assert_eq!(s.navigation.mode(), Mode::Fly);
    let mut w = Walker::new(Vec3::new(0.0, 5.0, 0.0), Vec3::new(0.0, 1.0, -1.0), Mode::Fly);
    walk(&s, &mut w, Steer::default(), 1.0);
    assert_eq!(w.eye, Vec3::new(0.0, 5.0, 0.0), "no gravity");
    walk(&s, &mut w, AHEAD, 1.0);
    assert!((w.eye - Vec3::new(0.0, 5.0 + 0.5f32.sqrt(), -(0.5f32.sqrt()))).length() < 1e-3, "{}", w.eye);
    walk(&s, &mut w, Steer { up: -1.0, ..Default::default() }, 10.0);
    assert!((w.eye.y - 0.25).abs() < 1e-3, "stops its radius above the floor: {}", w.eye);
}
