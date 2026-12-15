//! X3D 4 Followers through real scenes: ROUTEd and SAI-driven chasers and dampers.

use glam::{Quat, Vec3};
use x3d_scene::parse_str;
use x3d_scene::runtime::Value;

fn x3d(body: &str) -> String {
    format!("<X3D><Scene>{body}</Scene></X3D>")
}

fn at(s: &x3d_scene::Scene) -> Vec3 {
    s.draws[0].transform.transform_point3(Vec3::ZERO)
}

#[test]
fn a_position_damper_glides_a_transform_to_its_destination_and_stops() {
    let mut s = parse_str(&x3d("
      <Transform DEF='Ball'><Shape><Sphere/></Shape></Transform>
      <PositionDamper DEF='D' tau='0.4' order='3' initialValue='0 0 0' initialDestination='3 0 0'/>
      <ROUTE fromNode='D' fromField='value_changed' toNode='Ball' toField='set_translation'/>"))
    .unwrap();
    let mut last = 0.0;
    let mut events = 0;
    for k in 0..=600 {
        events = s.advance(f64::from(k) / 60.0).events;
        let x = at(&s).x;
        assert!(x >= last - 1e-6, "monotone: {last} → {x} at frame {k}");
        last = x;
    }
    assert!((at(&s) - Vec3::new(3.0, 0.0, 0.0)).length() < 1e-6, "ends exactly on the destination: {}", at(&s));
    assert_eq!(events, 0, "a stopped damper sends nothing");
}

#[test]
fn a_third_order_damper_starts_gently() {
    let mut s = parse_str(&x3d("
      <Transform DEF='Ball'><Shape><Sphere/></Shape></Transform>
      <PositionDamper DEF='D' tau='0.5' order='3' initialValue='0 0 0' initialDestination='1 0 0'/>
      <ROUTE fromNode='D' fromField='value_changed' toNode='Ball' toField='set_translation'/>"))
    .unwrap();
    s.advance(0.0);
    s.advance(0.05);
    let third = at(&s).x;
    let mut first = parse_str(&x3d("
      <Transform DEF='Ball'><Shape><Sphere/></Shape></Transform>
      <PositionDamper DEF='D' tau='0.5' order='1' initialValue='0 0 0' initialDestination='1 0 0'/>
      <ROUTE fromNode='D' fromField='value_changed' toNode='Ball' toField='set_translation'/>"))
    .unwrap();
    first.advance(0.0);
    first.advance(0.05);
    assert!(third < at(&first).x * 0.1, "order 3 {third} vs order 1 {}", at(&first).x);
}

#[test]
fn an_orientation_chaser_turns_a_transform_in_exactly_its_duration() {
    let mut s = parse_str(&x3d("
      <Transform DEF='Spin'><Transform translation='2 0 0'><Shape><Box/></Shape></Transform></Transform>
      <OrientationChaser DEF='C' duration='2'/>
      <ROUTE fromNode='C' fromField='value_changed' toNode='Spin' toField='set_rotation'/>"))
    .unwrap();
    s.advance(0.0);
    let quarter = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    let sent = s.inject("C", "set_destination", Value::Rotation(quarter), 0.0);
    assert!(sent.iter().any(|(_, f, v)| f == "isActive" && *v == Value::Bool(true)));
    s.advance(1.0);
    let half = at(&s);
    let expect = Quat::from_rotation_y(std::f32::consts::FRAC_PI_4) * Vec3::new(2.0, 0.0, 0.0);
    assert!((half - expect).length() < 1e-3, "halfway in time is halfway in angle: {half} vs {expect}");
    s.advance(1.9);
    assert!((at(&s) - Vec3::new(0.0, 0.0, -2.0)).length() > 1e-3, "not there before the duration");
    s.advance(2.0);
    assert!((at(&s) - Vec3::new(0.0, 0.0, -2.0)).length() < 1e-4, "there at the duration: {}", at(&s));
}

#[test]
fn a_colour_damper_fades_a_material() {
    let mut s = parse_str(&x3d("
      <Shape><Appearance><Material DEF='M' diffuseColor='1 0 0'/></Appearance><Box/></Shape>
      <ColorDamper DEF='D' tau='0.3' order='1' initialValue='1 0 0' initialDestination='1 0 0'/>
      <ROUTE fromNode='D' fromField='value_changed' toNode='M' toField='set_diffuseColor'/>"))
    .unwrap();
    s.advance(0.0);
    s.inject("D", "set_destination", Value::Vec3(Vec3::new(0.0, 0.0, 1.0)), 0.0);
    s.advance(0.3 * std::f64::consts::LN_2);
    let c = s.draws[0].material.diffuse;
    // 39.3.2's equations act on the colour values: half way from red to blue is (½, 0, ½).
    assert!((c - Vec3::new(0.5, 0.0, 0.5)).length() < 0.02, "half way in RGB: {c}");
    s.advance(10.0);
    assert!((s.draws[0].material.diffuse - Vec3::Z).length() < 1e-6);
}

#[test]
fn a_chaser_fed_every_frame_by_an_interpolator_settles() {
    // The destination jumps at half the cycle; the interpolator sends it every frame regardless.
    let mut s = parse_str(&x3d("
      <Transform DEF='Ball'><Shape><Sphere/></Shape></Transform>
      <TimeSensor DEF='T' cycleInterval='4' loop='true'/>
      <PositionInterpolator DEF='Step' key='0 0.5 0.5 1' keyValue='0 0 0, 0 0 0, 0 2 0, 0 2 0'/>
      <PositionChaser DEF='C' duration='0.5'/>
      <ROUTE fromNode='T' fromField='fraction_changed' toNode='Step' toField='set_fraction'/>
      <ROUTE fromNode='Step' fromField='value_changed' toNode='C' toField='set_destination'/>
      <ROUTE fromNode='C' fromField='value_changed' toNode='Ball' toField='set_translation'/>"))
    .unwrap();
    for k in 0..=(60 * 3) {
        s.advance(f64::from(k) / 60.0);
    }
    assert!((at(&s).y - 2.0).abs() < 1e-5, "0.5 s after the jump at 2 s it has arrived: {}", at(&s));
}

#[test]
fn array_followers_run() {
    let s = parse_str(&x3d("<CoordinateChaser DEF='C'/><Shape><Box/></Shape>")).unwrap();
    assert!(!s.report.ignored.keys().any(|k| k.starts_with("CoordinateChaser")), "{:?}", s.report.ignored);
}
