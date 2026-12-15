//! HAnim humanoids: skeleton, skin, sites, displacers and motions, through whole scenes.

use glam::Vec3;
use x3d_scene::runtime::Value;
use x3d_scene::{Scene, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

/// A two-joint "arm": a strip of four points along +X, the first two bound to the shoulder, the last two to the
/// elbow (at x = 1), the third half and half.
const ARM: &str = "
<HAnimHumanoid DEF='H'>
  <HAnimJoint containerField='skeleton' DEF='Shoulder' name='l_shoulder' skinCoordIndex='0 1 2' skinCoordWeight='1 1 0.5'>
    <HAnimJoint DEF='Elbow' name='l_elbow' center='1 0 0' skinCoordIndex='2 3' skinCoordWeight='0.5 1'>
      <HAnimDisplacer DEF='Bulge' coordIndex='3' displacements='0 0 1' weight='0'/>
      <HAnimSite DEF='Tip' translation='2 0 0'><Shape><Sphere radius='0.1'/></Shape></HAnimSite>
    </HAnimJoint>
  </HAnimJoint>
  <HAnimJoint USE='Shoulder' containerField='joints'/>
  <HAnimJoint USE='Elbow' containerField='joints'/>
  <HAnimSite USE='Tip' containerField='sites'/>
  <Shape containerField='skin'>
    <IndexedFaceSet coordIndex='0 1 2 3 -1'><Coordinate USE='SkinCoord'/></IndexedFaceSet>
  </Shape>
  <Coordinate DEF='SkinCoord' containerField='skinCoord' point='0 0 0, 0.5 0 0, 1 0 0, 2 0 0'/>
</HAnimHumanoid>";

fn skin_points(s: &Scene) -> Vec<Vec3> {
    let m = &s.morphs[s.skins[0].morphs[0] as usize];
    m.points.clone()
}

#[test]
fn a_humanoid_loads_its_skeleton_once_and_reports_nothing() {
    let s = scene(ARM);
    assert!(s.report.is_lossless(), "{}", s.report);
    // The skin and the site's sphere; the USEs in joints / sites are lists, not drawn again.
    assert_eq!(s.draws.len(), 2);
    assert_eq!(s.skins.len(), 1);
    assert_eq!(s.skins[0].joints.len(), 2);
    assert_eq!(skin_points(&s), vec![Vec3::ZERO, Vec3::new(0.5, 0.0, 0.0), Vec3::X, Vec3::new(2.0, 0.0, 0.0)]);
}

#[test]
fn turning_a_joint_bends_the_skin_it_binds() {
    let mut s = scene(&format!(
        "{ARM}<OrientationInterpolator DEF='Bend' key='0 1' keyValue='0 0 1 0, 0 0 1 1.5707963'/>
         <ROUTE fromNode='Bend' fromField='value_changed' toNode='Elbow' toField='set_rotation'/>"
    ));
    s.inject("Bend", "set_fraction", Value::Float(1.0), 0.0);
    let p = skin_points(&s);
    // The elbow turns a quarter about +Z round x = 1: the end point goes from (2, 0) to (1, 1).
    assert!(p[0].abs_diff_eq(Vec3::ZERO, 1e-5) && p[1].abs_diff_eq(Vec3::new(0.5, 0.0, 0.0), 1e-5), "{p:?}");
    assert!(p[3].abs_diff_eq(Vec3::new(1.0, 1.0, 0.0), 1e-5), "{p:?}");
    // The point on the joint itself stays (it is on the axis).
    assert!(p[2].abs_diff_eq(Vec3::X, 1e-5), "{p:?}");
    // The site moves with its joint.
    let site = s.draws.iter().find(|d| d.mesh.label.contains("Sphere")).unwrap();
    assert!(site.transform.transform_point3(Vec3::ZERO).abs_diff_eq(Vec3::new(1.0, 1.0, 0.0), 1e-5));
}

#[test]
fn a_half_weighted_point_moves_half_way() {
    let mut s = scene(&format!(
        "{ARM}<PositionInterpolator DEF='Lift' key='0 1' keyValue='0 0 0, 0 1 0'/>
         <ROUTE fromNode='Lift' fromField='value_changed' toNode='Elbow' toField='set_translation'/>"
    ));
    s.inject("Lift", "set_fraction", Value::Float(1.0), 0.0);
    let p = skin_points(&s);
    assert!(p[2].abs_diff_eq(Vec3::new(1.0, 0.5, 0.0), 1e-5), "{p:?}");
    assert!(p[3].abs_diff_eq(Vec3::new(2.0, 1.0, 0.0), 1e-5), "{p:?}");
}

#[test]
fn a_displacer_weight_pushes_its_points() {
    let mut s = scene(&format!(
        "{ARM}<ScalarInterpolator DEF='W' key='0 1' keyValue='0 0.5'/>
         <ROUTE fromNode='W' fromField='value_changed' toNode='Bulge' toField='set_weight'/>"
    ));
    s.inject("W", "set_fraction", Value::Float(1.0), 0.0);
    assert!(skin_points(&s)[3].abs_diff_eq(Vec3::new(2.0, 0.0, 0.5), 1e-5));
}

#[test]
fn a_motion_plays_its_frames_onto_named_joints() {
    let mut s = scene(&ARM.replace(
        "</HAnimHumanoid>",
        "<HAnimMotion containerField='motions' joints='l_elbow' channels='1 Zrotation' values='0 0.5 1.5707963' \
         frameDuration='0.5'/></HAnimHumanoid>",
    ));
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.motions.len(), 1);
    assert_eq!(s.motions[0].frames, 3);
    let c = s.advance(1.2);
    assert!(c.transforms && c.morphs);
    // Frame 2 (from 1.0 s): a quarter turn.
    assert!(skin_points(&s)[3].abs_diff_eq(Vec3::new(1.0, 1.0, 0.0), 1e-5), "{:?}", skin_points(&s));
    // A one-shot motion stays on its last frame.
    s.advance(9.0);
    assert!(skin_points(&s)[3].abs_diff_eq(Vec3::new(1.0, 1.0, 0.0), 1e-5));
}

#[test]
fn a_disabled_motion_waits_for_enabled() {
    let mut s = scene(&format!(
        "{}<BooleanFilter DEF='F'/><ROUTE fromNode='F' fromField='inputTrue' toNode='M' toField='set_enabled'/>",
        ARM.replace(
            "</HAnimHumanoid>",
            "<HAnimMotion DEF='M' enabled='false' containerField='motions' joints='l_elbow' channels='1 Zrotation' \
             values='0 1.5707963'/></HAnimHumanoid>",
        )
    ));
    s.advance(0.5);
    assert!(skin_points(&s)[3].abs_diff_eq(Vec3::new(2.0, 0.0, 0.0), 1e-5));
    s.inject("M", "set_enabled", Value::Bool(true), 1.0);
    s.advance(1.0);
    s.advance(1.15);
    assert!(skin_points(&s)[3].abs_diff_eq(Vec3::new(1.0, 1.0, 0.0), 1e-5), "{:?}", skin_points(&s));
}

#[test]
fn humanoid_joints_are_transforms_for_scripts_and_routes() {
    let mut s = scene(&format!(
        "{ARM}<OrientationInterpolator DEF='Spin' key='0 1' keyValue='0 1 0 0, 0 1 0 3.14159265'/>
         <ROUTE fromNode='Spin' fromField='value_changed' toNode='H' toField='set_rotation'/>"
    ));
    s.inject("Spin", "set_fraction", Value::Float(1.0), 0.0);
    // The whole humanoid turns; the skin turns with it (its points stay in the humanoid's space).
    let d = &s.draws[s.draws.iter().position(|d| d.mesh.label.contains("IndexedFaceSet")).unwrap()];
    assert!(d.transform.transform_point3(Vec3::new(2.0, 0.0, 0.0)).abs_diff_eq(Vec3::new(-2.0, 0.0, 0.0), 1e-5));
    assert!(skin_points(&s)[3].abs_diff_eq(Vec3::new(2.0, 0.0, 0.0), 1e-5), "the skin is not posed twice");
}

#[test]
fn the_sample_scene_loads_without_loss() {
    let mut s = x3d_scene::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes/31_hanim.x3d")).unwrap();
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.skins.len(), 2);
    assert_eq!(s.skins[1].displacers.len(), 1, "the right one breathes");
    assert_eq!(s.motions.len(), 1);
    let before = s.morphs.iter().map(|m| m.generation).collect::<Vec<_>>();
    assert!(s.advance(0.3).morphs);
    assert!(s.morphs.iter().zip(&before).all(|(m, b)| m.generation > *b), "both skins move");
}

/// 26.3.4: a motion played backwards (startFrame 3, endFrame 0), a disabled channel left alone, frameIndex and
/// elapsedTime sent as frames show, and next / previous stepping towards endFrame and wrapping at the ends.
#[test]
fn a_motion_plays_backwards_steps_by_hand_and_sends_its_frames() {
    let motion = |increment: i32| {
        format!(
            "<HAnimHumanoid name='M'><HAnimJoint DEF='Root' name='humanoid_root' containerField='skeleton'>\
             <HAnimJoint DEF='Hip' name='l_hip'/></HAnimJoint>\
             <HAnimJoint USE='Root' containerField='joints'/><HAnimJoint USE='Hip' containerField='joints'/>\
             <HAnimMotion DEF='Mo' containerField='motions' joints='l_hip humanoid_root' \
             channels='1 Yposition 1 Xposition' channelsEnabled='false true' frameDuration='0.25' \
             frameIncrement='{increment}' startFrame='3' endFrame='0' loop='true' values='1 10 2 20 3 30 4 40'/>\
             </HAnimHumanoid><BooleanFilter DEF='F'/>\
             <ROUTE fromNode='Mo' fromField='frameIndex_changed' toNode='F' toField='set_boolean'/>\
             <Transform DEF='Sink'/>\
             <ROUTE fromNode='Root' fromField='translation_changed' toNode='Sink' toField='set_translation'/>\
             <ROUTE fromNode='Hip' fromField='translation_changed' toNode='Sink' toField='set_translation'/>"
        )
    };
    let sent = |e: &[(String, String, Value)], f: &str| e.iter().find(|x| x.0 == "Mo" && x.1 == f).map(|x| x.2);
    let mut s = scene(&motion(-1));
    assert_eq!(s.initial_value("Mo", "frameCount"), Some(Value::Int(4)));
    // Load: startFrame 3 shows; the hip's disabled Y channel leaves it where it was. (The ROUTEs give the
    // joints their event-graph nodes, so their state can be read.)
    let e = s.inject("", "", Value::Bool(true), 0.0);
    assert_eq!(sent(&e, "frameIndex"), Some(Value::Int(3)));
    assert_eq!(s.initial_value("Root", "translation"), Some(Value::Vec3(Vec3::new(40.0, 0.0, 0.0))));
    assert_eq!(s.initial_value("Hip", "translation"), Some(Value::Vec3(Vec3::ZERO)));
    // A frame later it has stepped back one, and says how long it has run.
    let e = s.inject("", "", Value::Bool(true), 0.25);
    assert_eq!(sent(&e, "frameIndex"), Some(Value::Int(2)));
    assert_eq!(sent(&e, "elapsedTime"), Some(Value::Time(0.25)));
    // By hand (frameIncrement 0): next goes towards endFrame (down), previous back up, wrapping at the ends.
    let mut s = scene(&motion(0));
    s.inject("", "", Value::Bool(true), 0.0);
    assert_eq!(sent(&s.inject("Mo", "next", Value::Bool(true), 0.1), "frameIndex"), Some(Value::Int(2)));
    assert_eq!(sent(&s.inject("Mo", "previous", Value::Bool(true), 0.2), "frameIndex"), Some(Value::Int(3)));
    assert_eq!(sent(&s.inject("Mo", "previous", Value::Bool(true), 0.3), "frameIndex"), Some(Value::Int(0)));
    assert_eq!(sent(&s.inject("Mo", "next", Value::Bool(false), 0.4), "frameIndex"), None);
}
