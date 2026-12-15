//! A viewer's camera follows the scene's view rig through a NavigationInfo transition (23.4.4).

use glam::Vec3;
use x3d_render::headless::{Glide, camera_for, follow_viewpoint};
use x3d_scene::runtime::{LOAD_TIME, Value};

fn scene(kind: &str, jump: bool) -> x3d_scene::Scene {
    let mut s = x3d_scene::parse_str(&format!(
        "<X3D><Scene>
           <NavigationInfo transitionType='\"{kind}\"' transitionTime='2'/>
           <Viewpoint DEF='A' position='0 0 10'/>
           <Viewpoint DEF='B' position='20 0 10' jump='{jump}'/>
           <Shape><Box/></Shape>
           <WorldInfo><MetadataString name='sync' value='\"B\"'/></WorldInfo>
         </Scene></X3D>"
    ))
    .unwrap();
    s.drive_viewer();
    s
}

/// Bind B at t = 1 s from a camera at A; then advance to `t` and follow. The camera's eye.
fn eye_at(s: &mut x3d_scene::Scene, times: &[f64]) -> Vec<Vec3> {
    let mut camera = camera_for(s, None);
    let mut glide: Glide = None;
    s.set_view(camera.viewer(1.0), 64, 64);
    let (changes, _) = s.step_traced(LOAD_TIME + 1.0, &[("B".into(), "bind".into(), Value::Bool(true))], None);
    follow_viewpoint(s, changes.viewpoint, &mut camera, &mut glide);
    let mut eyes = vec![camera.eye()];
    for &t in times {
        s.set_view(camera.viewer(1.0), 64, 64);
        let (changes, _) = s.step_traced(LOAD_TIME + t, &[], None);
        follow_viewpoint(s, changes.viewpoint, &mut camera, &mut glide);
        eyes.push(camera.eye());
    }
    eyes
}

#[test]
fn linear_glides_along_the_line_and_lands_on_the_viewpoint() {
    let mut s = scene("LINEAR", true);
    let eyes = eye_at(&mut s, &[2.0, 3.0, 4.0]);
    assert!(eyes[0].distance(Vec3::new(0.0, 0.0, 10.0)) < 1e-3, "starts at A: {eyes:?}");
    assert!(eyes[1].distance(Vec3::new(10.0, 0.0, 10.0)) < 1e-3, "half way at 1 s of 2: {eyes:?}");
    assert!(eyes[2].distance(Vec3::new(20.0, 0.0, 10.0)) < 1e-3, "lands on B: {eyes:?}");
    assert_eq!(eyes[3], eyes[2], "and stays");
}

#[test]
fn teleport_lands_at_once_and_jump_false_stays() {
    let mut s = scene("TELEPORT", true);
    let eyes = eye_at(&mut s, &[]);
    assert!(eyes[0].distance(Vec3::new(20.0, 0.0, 10.0)) < 1e-3, "{eyes:?}");
    let mut s = scene("LINEAR", false);
    let eyes = eye_at(&mut s, &[2.0, 4.0]);
    assert!(eyes.iter().all(|e| e.distance(Vec3::new(0.0, 0.0, 10.0)) < 1e-3), "{eyes:?}");
}
