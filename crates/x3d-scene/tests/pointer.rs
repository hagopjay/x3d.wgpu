//! Picking and the pointing-device sensors: TouchSensor, PlaneSensor, CylinderSensor, SphereSensor.

use glam::{Quat, Vec2, Vec3};
use x3d_scene::pointer::PointerKind::{Down, Move, Up};
use x3d_scene::runtime::{AnimNode, Local, Target, Value};
use x3d_scene::{Scene, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

/// The ray from `eye` through `at`.
fn ray(eye: Vec3, at: Vec3) -> (Vec3, Vec3) {
    (eye, (at - eye).normalize())
}

fn id(s: &Scene, def: &str) -> u32 {
    s.animation.names.iter().position(|n| n == def).unwrap() as u32
}

/// The events sensor `def` sent, by field.
fn sent(s: &Scene, events: &[(u32, &'static str, Value)], def: &str) -> Vec<(&'static str, Value)> {
    let i = id(s, def);
    events.iter().filter(|e| e.0 == i).map(|e| (e.1, e.2)).collect()
}

fn field(s: &Scene, events: &[(u32, &'static str, Value)], def: &str, f: &str) -> Option<Value> {
    sent(s, events, def).into_iter().rev().find(|e| e.0 == f).map(|e| e.1)
}

/// The live translation and rotation of Transform `def`.
fn trs(s: &Scene, def: &str) -> (Vec3, Quat) {
    let Some(AnimNode::Target(Target::Transform { nodes, .. })) = s.anim_node(def) else { panic!("{def}") };
    let Local::Trs(t) = s.nodes[nodes[0] as usize].local else { panic!() };
    (t.translation, t.rotation)
}

const EYE: Vec3 = Vec3::new(0.0, 0.0, 10.0);

const TOUCH: &str = "
  <Group><TouchSensor DEF='Touch'/><Shape><Box/></Shape></Group>
  <Transform DEF='Marker'/>
  <ROUTE fromNode='Touch' fromField='hitPoint_changed' toNode='Marker' toField='set_translation'/>";

#[test]
fn picking_finds_the_nearest_shown_triangle() {
    let s = scene(
        "<Transform translation='0 0 -5'><Shape><Box/></Shape></Transform>
         <Shape><Sphere radius='0.5'/></Shape>
         <Switch whichChoice='-1'><Shape><Box size='5 5 5'/></Shape></Switch>",
    );
    let (o, d) = ray(EYE, Vec3::ZERO);
    let hit = s.pick(o, d).expect("the sphere is in the way");
    assert_eq!(hit.draw, 1);
    assert!((hit.point - Vec3::new(0.0, 0.0, 0.5)).length() < 0.02, "{}", hit.point);
    assert!((hit.normal - Vec3::Z).length() < 0.05, "{}", hit.normal);
    let (o, d) = ray(EYE, Vec3::new(0.6, 0.0, 0.0));
    let past = s.pick(o, d).expect("the box behind");
    assert_eq!(past.draw, 0, "the sphere is missed, the hidden Switch child is not hit");
    assert!(s.pick(Vec3::new(0.0, 0.0, 10.0), Vec3::Z).is_none(), "looking away");
}

#[test]
fn touch_sensor_hover_press_release() {
    let mut s = scene(TOUCH);
    let (o, d) = ray(EYE, Vec3::ZERO);
    let p = s.pointer(o, d, Move, 1.0);
    assert!(p.captured);
    assert_eq!(field(&s, &p.events, "Touch", "isOver"), Some(Value::Bool(true)));
    let Some(Value::Vec3(hit)) = field(&s, &p.events, "Touch", "hitPoint") else { panic!("{:?}", p.events) };
    assert!((hit - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-4, "{hit}");
    assert_eq!(field(&s, &p.events, "Touch", "hitNormal"), Some(Value::Vec3(Vec3::Z)));
    let Some(Value::Vec2(tc)) = field(&s, &p.events, "Touch", "hitTexCoord") else { panic!() };
    assert!((tc - Vec2::splat(0.5)).length() < 1e-4, "the middle of a face: {tc}");
    assert!((trs(&s, "Marker").0 - hit).length() < 1e-4, "hitPoint is ROUTEd on");

    let p = s.pointer(o, d, Down, 1.0);
    assert_eq!(sent(&s, &p.events, "Touch").iter().filter(|e| e.0 == "isActive").count(), 1);
    assert_eq!(field(&s, &p.events, "Touch", "isActive"), Some(Value::Bool(true)));
    let p = s.pointer(o, d, Up, 1.5);
    assert_eq!(field(&s, &p.events, "Touch", "isActive"), Some(Value::Bool(false)));
    assert!(matches!(field(&s, &p.events, "Touch", "touchTime"), Some(Value::Time(_))));

    // Off the box: isOver goes FALSE once.
    let (o, d) = ray(EYE, Vec3::new(5.0, 0.0, 0.0));
    let p = s.pointer(o, d, Move, 2.0);
    assert!(!p.captured);
    assert_eq!(sent(&s, &p.events, "Touch"), vec![("isOver", Value::Bool(false))]);
    assert!(s.pointer(o, d, Move, 2.1).events.is_empty());
}

#[test]
fn a_release_off_the_shape_sends_no_touch_time() {
    let mut s = scene(TOUCH);
    let (o, d) = ray(EYE, Vec3::ZERO);
    s.pointer(o, d, Down, 1.0);
    let (o, d) = ray(EYE, Vec3::new(5.0, 0.0, 0.0));
    let p = s.pointer(o, d, Move, 1.1);
    assert_eq!(field(&s, &p.events, "Touch", "isOver"), Some(Value::Bool(false)));
    assert!(p.captured, "still held");
    let p = s.pointer(o, d, Up, 1.2);
    assert_eq!(field(&s, &p.events, "Touch", "isActive"), Some(Value::Bool(false)));
    assert_eq!(field(&s, &p.events, "Touch", "touchTime"), None);
}

#[test]
fn shapes_in_front_block_and_the_lowest_enabled_sensors_win() {
    let mut s = scene(
        "<Group><TouchSensor DEF='High'/>
           <Group><TouchSensor DEF='LowA'/><TouchSensor DEF='LowB'/><Shape><Box/></Shape></Group>
           <Transform translation='4 0 0'><Shape><Box/></Shape></Transform>
         </Group>
         <Transform translation='4 0 3'><Shape><Box size='1 1 1'/></Shape></Transform>
         <ROUTE fromNode='High' fromField='isOver' toNode='LowA' toField='set_enabled'/>",
    );
    let (o, d) = ray(EYE, Vec3::ZERO);
    let p = s.pointer(o, d, Move, 1.0);
    let over: Vec<u32> = p.events.iter().filter(|e| e.1 == "isOver").map(|e| e.0).collect();
    assert_eq!(over, vec![id(&s, "LowA"), id(&s, "LowB")], "both of the lowest level, not the outer one");
    assert_eq!(s.sensors_over(0), vec![id(&s, "LowA"), id(&s, "LowB")]);

    // The right box sits behind a box that no sensor senses.
    let (o, d) = ray(Vec3::new(4.0, 0.0, 10.0), Vec3::new(4.0, 0.0, 0.0));
    s.pointer(o, d, Move, 2.0);
    assert!(s.animation.pointer.over.is_empty(), "blocked");
    let (o, d) = ray(Vec3::new(4.0, 0.9, 10.0), Vec3::new(4.0, 0.9, 0.0));
    s.pointer(o, d, Move, 2.0);
    assert_eq!(s.animation.pointer.over, vec![id(&s, "High")], "past the blocker, the outer sensor");
}

#[test]
fn a_disabled_sensor_passes_the_pointer_up_the_tree() {
    let mut s = scene(
        "<Group><TouchSensor DEF='High'/>
           <Group><TouchSensor DEF='Low' enabled='false'/><Shape><Box/></Shape></Group></Group>",
    );
    let (o, d) = ray(EYE, Vec3::ZERO);
    s.pointer(o, d, Move, 1.0);
    assert_eq!(s.animation.pointer.over, vec![id(&s, "High")]);
}

const PLANE: &str = "
  <Group><PlaneSensor DEF='Drag'/><Transform DEF='Puck'><Shape><Box/></Shape></Transform></Group>
  <ROUTE fromNode='Drag' fromField='translation_changed' toNode='Puck' toField='set_translation'/>";

#[test]
fn plane_sensor_drags_and_keeps_its_offset() {
    let mut s = scene(PLANE);
    let (o, d) = ray(EYE, Vec3::ZERO);
    assert!(s.pointer(o, d, Down, 1.0).captured);
    // The plane through the press point is z = 1.
    let (o, d) = ray(EYE, Vec3::new(1.0, 0.5, 1.0));
    let p = s.pointer(o, d, Move, 1.1);
    let Some(Value::Vec3(t)) = field(&s, &p.events, "Drag", "translation") else { panic!("{:?}", p.events) };
    assert!((t - Vec3::new(1.0, 0.5, 0.0)).length() < 1e-4, "{t}");
    assert!((trs(&s, "Puck").0 - t).length() < 1e-4);
    let p = s.pointer(o, d, Up, 1.2);
    assert_eq!(field(&s, &p.events, "Drag", "offset"), Some(Value::Vec3(t)), "autoOffset");

    // A second drag starts from there.
    let (o, d) = ray(EYE, Vec3::new(1.0, 0.5, 1.0));
    s.pointer(o, d, Down, 2.0);
    let (o, d) = ray(EYE, Vec3::new(1.0, -0.5, 1.0));
    s.pointer(o, d, Move, 2.1);
    assert!((trs(&s, "Puck").0 - Vec3::new(1.0, -0.5, 0.0)).length() < 1e-4, "{}", trs(&s, "Puck").0);
}

#[test]
fn plane_sensor_clamps_to_a_line() {
    let mut s = scene(
        &PLANE.replace("<PlaneSensor DEF='Drag'/>", "<PlaneSensor DEF='Drag' minPosition='-2 0' maxPosition='2 0'/>"),
    );
    let (o, d) = ray(EYE, Vec3::ZERO);
    s.pointer(o, d, Down, 1.0);
    let (o, d) = ray(EYE, Vec3::new(3.0, 1.0, 1.0));
    s.pointer(o, d, Move, 1.1);
    assert!((trs(&s, "Puck").0 - Vec3::new(2.0, 0.0, 0.0)).length() < 1e-4, "{}", trs(&s, "Puck").0);
}

const CYLINDER: &str = "
  <Group><CylinderSensor DEF='Knob'/><Transform DEF='Dial'><Shape><Box/></Shape></Transform></Group>
  <ROUTE fromNode='Knob' fromField='rotation_changed' toNode='Dial' toField='set_rotation'/>";

#[test]
fn cylinder_sensor_from_the_side_turns_with_the_pointer() {
    let mut s = scene(CYLINDER);
    let (o, d) = ray(EYE, Vec3::ZERO);
    s.pointer(o, d, Down, 1.0);
    // 1 unit to the right on the front of a radius-1 cylinder: 1 radian, the front moving right.
    let (o, d) = ray(EYE, Vec3::new(1.0, 0.0, 1.0));
    s.pointer(o, d, Move, 1.1);
    let (_, q) = trs(&s, "Dial");
    let front = q * Vec3::Z;
    assert!((front - Vec3::new(1f32.sin(), 0.0, 1f32.cos())).length() < 1e-3, "{front}");
    s.pointer(o, d, Up, 1.2);
    // maxAngle stops the next turn.
    let mut s = scene(
        &CYLINDER.replace("<CylinderSensor DEF='Knob'/>", "<CylinderSensor DEF='Knob' minAngle='0' maxAngle='0.5'/>"),
    );
    let (o, d) = ray(EYE, Vec3::ZERO);
    s.pointer(o, d, Down, 1.0);
    let (o, d) = ray(EYE, Vec3::new(1.0, 0.0, 1.0));
    s.pointer(o, d, Move, 1.1);
    let (axis, angle) = trs(&s, "Dial").1.to_axis_angle();
    assert!((angle - 0.5).abs() < 1e-4 && (axis - Vec3::Y).length() < 1e-4, "{axis} {angle}");
}

#[test]
fn cylinder_sensor_from_above_turns_like_a_dial() {
    let mut s = scene(CYLINDER);
    let top = Vec3::new(0.0, 10.0, 0.0);
    let (o, d) = ray(top + Vec3::new(0.5, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0));
    s.pointer(o, d, Down, 1.0);
    let (o, d) = ray(top + Vec3::new(0.0, 0.0, -0.5), Vec3::new(0.0, 0.0, -0.5));
    s.pointer(o, d, Move, 1.1);
    let turned = trs(&s, "Dial").1 * Vec3::X;
    assert!((turned - Vec3::NEG_Z).length() < 1e-3, "+x turns to −z, a quarter turn about +y: {turned}");
}

#[test]
fn sphere_sensor_rolls_the_press_point_to_the_pointer() {
    let mut s = scene(
        "<Group><SphereSensor DEF='Ball'/><Transform DEF='Globe'><Shape><Sphere/></Shape></Transform></Group>
         <ROUTE fromNode='Ball' fromField='rotation_changed' toNode='Globe' toField='set_rotation'/>",
    );
    let (o, d) = ray(EYE, Vec3::ZERO);
    s.pointer(o, d, Down, 1.0);
    let target = Vec3::new(0.6, 0.0, 0.8); // on the unit sphere
    let (o, d) = ray(EYE, target);
    let p = s.pointer(o, d, Move, 1.1);
    let Some(Value::Vec3(track)) = field(&s, &p.events, "Ball", "trackPoint") else { panic!() };
    assert!((track.length() - 1.0).abs() < 0.03, "{track}");
    let (_, q) = trs(&s, "Globe");
    let moved = q * Vec3::new(0.0, 0.0, 1.0);
    assert!((moved - track.normalize()).length() < 1e-3, "{moved} vs {track}");
}

#[test]
fn sensors_inside_an_inline_and_around_it() {
    let dir = std::env::temp_dir().join(format!("x3d-pointer-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("part.x3d"),
        "<X3D><Scene><Group><TouchSensor DEF='Inner'/><Shape><Box/></Shape></Group>
           <Transform translation='4 0 0'><Shape><Box/></Shape></Transform>
           <Transform DEF='M'/>
           <ROUTE fromNode='Inner' fromField='hitPoint_changed' toNode='M' toField='translation'/></Scene></X3D>",
    )
    .unwrap();
    std::fs::write(
        dir.join("main.x3d"),
        "<X3D><Scene><Transform DEF='Pre'/><TimeSensor DEF='Tick'/>
           <Group><TouchSensor DEF='Outer'/><Transform translation='0 5 0'><Inline url='\"part.x3d\"'/></Transform></Group>
           <ROUTE fromNode='Outer' fromField='isOver' toNode='Tick' toField='enabled'/></Scene></X3D>",
    )
    .unwrap();
    let mut s = x3d_scene::load(dir.join("main.x3d")).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let (o, d) = ray(Vec3::new(0.0, 5.0, 10.0), Vec3::new(0.0, 5.0, 0.0));
    s.pointer(o, d, Move, 1.0);
    assert_eq!(s.animation.pointer.over, vec![id(&s, "Inner")], "the inlined sensor is nearer");
    let (_, hit) = (0, trs(&s, "M").0);
    assert!((hit - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-4, "hitPoint is in the sensor's space: {hit}");
    let (o, d) = ray(Vec3::new(4.0, 5.0, 10.0), Vec3::new(4.0, 5.0, 0.0));
    s.pointer(o, d, Move, 1.1);
    assert_eq!(s.animation.pointer.over, vec![id(&s, "Outer")], "only the outer one senses the other box");
}

#[test]
fn routed_sensors_count_as_run_and_lone_ones_as_ignored() {
    let s = scene(PLANE);
    assert!(s.report.ignored.keys().all(|k| !k.starts_with("PlaneSensor")), "{:?}", s.report.ignored);
    assert!(s.report.approximated.keys().all(|k| !k.starts_with("PlaneSensor")));
    let s = scene("<Group><SphereSensor/><Shape><Box/></Shape></Group>");
    assert!(s.report.ignored.keys().any(|k| k.starts_with("SphereSensor ")), "{:?}", s.report.ignored);
}

#[test]
fn a_scene_without_sensors_does_not_capture() {
    let mut s = scene("<Shape><Box/></Shape>");
    let (o, d) = ray(EYE, Vec3::ZERO);
    let p = s.pointer(o, d, Down, 1.0);
    assert!(!p.captured && p.events.is_empty());
}
