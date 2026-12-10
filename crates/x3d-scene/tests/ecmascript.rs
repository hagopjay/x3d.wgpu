//! ECMAScript Scripts, through whole scenes.
//!
//! Run with `cargo test -p x3d-scene --features ecmascript --test ecmascript`.
#![cfg(feature = "ecmascript")]

use glam::{Quat, Vec3};
use x3d_scene::ecmascript::JsHost;
use x3d_scene::envsense::Key;
use x3d_scene::runtime::{AnimNode, Local, Target, Value};
use x3d_scene::{Scene, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

fn trs(s: &Scene, def: &str) -> (Vec3, Quat) {
    let Some(AnimNode::Target(Target::Transform { nodes, .. })) = s.anim_node(def) else { panic!("{def}") };
    let Local::Trs(t) = s.nodes[nodes[0] as usize].local else { panic!() };
    (t.translation, t.rotation)
}

const ORBIT: &str = r#"
    <TimeSensor DEF="Clock" cycleInterval="4" loop="true"/>
    <Transform DEF="Moon"><Shape><Sphere/></Shape></Transform>
    <Script DEF="Orbit">
      <field name="set_fraction" type="SFFloat" accessType="inputOnly"/>
      <field name="radius" type="SFFloat" accessType="initializeOnly" value="2"/>
      <field name="center" type="SFVec3f" accessType="initializeOnly" value="0 1 0"/>
      <field name="position_changed" type="SFVec3f" accessType="outputOnly"/>
      <field name="spin_changed" type="SFRotation" accessType="outputOnly"/>
      <![CDATA[ecmascript:
        function set_fraction(f, now) {
          var a = f * 2 * Math.PI;
          position_changed = center.add(new SFVec3f(Math.cos(a), 0, -Math.sin(a)).multiply(radius));
          spin_changed = new SFRotation(0, 1, 0, a);
        }
      ]]>
    </Script>
    <ROUTE fromNode="Clock" fromField="fraction_changed" toNode="Orbit" toField="set_fraction"/>
    <ROUTE fromNode="Orbit" fromField="position_changed" toNode="Moon" toField="set_translation"/>
    <ROUTE fromNode="Orbit" fromField="spin_changed" toNode="Moon" toField="set_rotation"/>"#;

#[test]
fn a_script_moves_a_transform_from_a_time_sensor() {
    let mut s = scene(ORBIT);
    assert!(s.report.ignored.is_empty() && s.report.approximated.is_empty(), "{}", s.report);
    let mut js = JsHost::new(&s, |_| None);
    assert_eq!(js.running(), 1, "{:?}", js.log);
    s.advance_with(1.0, Some(&mut js)); // a quarter turn
    let (t, r) = trs(&s, "Moon");
    assert!(t.distance(Vec3::new(0.0, 1.0, -2.0)) < 1e-4, "{t}");
    assert!(r.angle_between(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2)) < 1e-3, "{r}");
    assert!(js.log.is_empty(), "{:?}", js.log);
}

#[test]
fn initialize_sends_at_load_and_fields_keep_their_values() {
    let mut s = scene(
        r#"<Transform DEF="T"/><Shape><Appearance><Material DEF="M"/></Appearance><Box/></Shape>
        <Script DEF="S">
          <field name="start" type="SFVec3f" accessType="initializeOnly" value="1 2 3"/>
          <field name="steps" type="MFFloat" accessType="initializeOnly" value="0.5, 1.5 2"/>
          <field name="label" type="SFString" accessType="initializeOnly" value='"hello world"'/>
          <field name="pos" type="SFVec3f" accessType="outputOnly"/>
          <field name="tint" type="SFColor" accessType="outputOnly"/>
          <![CDATA[
            function initialize() {
              pos = start.multiply(steps[2]);
              var c = new SFColor(0, 0, 0);
              c.setHSV(0, 1, 1);
              tint = c;
              print(label, steps.length, start);
            }
          ]]>
        </Script>
        <ROUTE fromNode="S" fromField="pos" toNode="T" toField="translation"/>
        <ROUTE fromNode="S" fromField="tint" toNode="M" toField="diffuseColor"/>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    assert_eq!(js.log, ["S: hello world 3 1 2 3"]);
    let c = s.advance_with(0.0, Some(&mut js));
    assert!(c.materials);
    assert_eq!(trs(&s, "T").0, Vec3::new(2.0, 4.0, 6.0));
    // initialize runs once.
    s.advance_with(1.0, Some(&mut js));
    assert_eq!(js.log.len(), 1);
}

#[test]
fn in_place_changes_and_input_output_fields() {
    let mut s = scene(
        r#"<Transform DEF="T"/>
        <Script DEF="S">
          <field name="nudge" type="SFFloat" accessType="inputOnly"/>
          <field name="pos" type="SFVec3f" accessType="inputOutput" value="0 0 0"/>
          <field name="count" type="SFInt32" accessType="inputOutput" value="0"/>
          <![CDATA[
            function nudge(d) { pos.x += d; }      // a component, in place
            function set_count(c) { print('count is now', count); }
          ]]>
        </Script>
        <ROUTE fromNode="S" fromField="pos_changed" toNode="T" toField="set_translation"/>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    let ev = s.inject_with("S", "nudge", Value::Float(0.5), 1.0, Some(&mut js));
    assert!(ev.contains(&("S".into(), "pos".into(), Value::Vec3(Vec3::new(0.5, 0.0, 0.0)))), "{ev:?}");
    s.inject_with("S", "nudge", Value::Float(0.25), 2.0, Some(&mut js));
    assert_eq!(trs(&s, "T").0, Vec3::new(0.75, 0.0, 0.0));
    // An event into an inputOutput field sets it and calls set_<name>, and is not sent back out.
    let ev = s.inject_with("S", "set_count", Value::Int(7), 3.0, Some(&mut js));
    assert!(!ev.iter().any(|(d, f, _)| d == "S" && f == "count"), "{ev:?}");
    assert_eq!(js.log, ["S: count is now 7"]);
}

#[test]
fn strings_flow_from_a_string_sensor_through_a_script() {
    let mut s = scene(
        r#"<StringSensor DEF="Typed"/>
        <Switch DEF="Sw" whichChoice="-1"><Shape><Box/></Shape><Shape><Sphere/></Shape></Switch>
        <Script DEF="S">
          <field name="text" type="SFString" accessType="inputOnly"/>
          <field name="choice" type="SFInt32" accessType="outputOnly"/>
          <field name="shout" type="SFString" accessType="outputOnly"/>
          <![CDATA[
            function text(t) { choice = t.length % 2; shout = t.toUpperCase() + '!'; }
          ]]>
        </Script>
        <ROUTE fromNode="Typed" fromField="enteredText" toNode="S" toField="text"/>
        <ROUTE fromNode="S" fromField="choice" toNode="Sw" toField="whichChoice"/>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    s.key(Key::Char('h'), true);
    s.key(Key::Char('i'), true);
    s.key(Key::Char('!'), true);
    let ev = s.inject_with("", "", Value::Bool(true), 1.0, Some(&mut js));
    let shouts: Vec<&str> =
        ev.iter().filter(|(d, f, _)| d == "S" && f == "shout").filter_map(|(_, _, v)| s.string(*v)).collect();
    assert_eq!(shouts, ["H!", "HI!", "HI!!"]);
    assert_eq!(s.switches, [1]);
}

#[test]
fn errors_and_runaway_loops_are_logged_and_the_scene_goes_on() {
    let mut s = scene(
        r#"<Transform DEF="T"/>
        <Script DEF="Bad"><![CDATA[ function initialize( { ]]></Script>
        <Script DEF="Loop">
          <field name="go" type="SFBool" accessType="inputOnly"/>
          <field name="out" type="SFVec3f" accessType="outputOnly"/>
          <![CDATA[ function go() { while (true) {} } ]]>
        </Script>
        <Script DEF="Throw">
          <field name="go" type="SFBool" accessType="inputOnly"/>
          <![CDATA[ function go() { undefinedThing.x = 1; } ]]>
        </Script>
        <Script DEF="Good">
          <field name="go" type="SFBool" accessType="inputOnly"/>
          <field name="out" type="SFVec3f" accessType="outputOnly"/>
          <![CDATA[ function go() { out = new SFVec3f(1, 2, 3); } ]]>
        </Script>
        <ROUTE fromNode="Good" fromField="out" toNode="T" toField="translation"/>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    assert_eq!(js.running(), 3);
    assert!(js.log[0].starts_with("Script Bad: did not load"), "{:?}", js.log);
    for def in ["Loop", "Throw", "Good"] {
        s.inject_with(def, "go", Value::Bool(true), 1.0, Some(&mut js));
    }
    assert!(js.log.iter().any(|l| l.starts_with("Script Loop: go:")), "{:?}", js.log);
    assert!(js.log.iter().any(|l| l.starts_with("Script Throw: go:")), "{:?}", js.log);
    assert_eq!(trs(&s, "T").0, Vec3::new(1.0, 2.0, 3.0));
}

#[test]
fn rotation_and_vector_methods_match_the_binding() {
    let mut s = scene(
        r#"<Script DEF="S">
          <field name="check" type="SFBool" accessType="inputOnly"/>
          <![CDATA[
            function near(a, b) { return Math.abs(a - b) < 1e-6; }
            function check() {
              var r = new SFRotation(new SFVec3f(1, 0, 0), new SFVec3f(0, 1, 0));
              var v = r.multVec(new SFVec3f(1, 0, 0));
              print(near(v.x, 0) && near(v.y, 1) && near(v.z, 0));
              var q = new SFRotation(0, 0, 1, Math.PI / 2).multiply(new SFRotation(0, 0, 1, Math.PI / 2));
              print(near(q.angle, Math.PI) && near(q.z, 1));
              var h = new SFRotation(0, 1, 0, 0).slerp(new SFRotation(0, 1, 0, Math.PI), 0.5);
              print(near(h.angle, Math.PI / 2));
              print(new SFVec3f(1, 0, 0).cross(new SFVec3f(0, 1, 0)).toString(), new SFVec2f(3, 4).length());
              print(r.inverse().multiply(r).angle < 1e-6);
              print(new SFVec3f(1, 2, 3)[1]);
            }
          ]]>
        </Script>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    s.inject_with("S", "check", Value::Bool(true), 1.0, Some(&mut js));
    assert_eq!(js.log, ["S: true", "S: true", "S: true", "S: 0 0 1 5", "S: true", "S: 2"]);
}

#[test]
fn code_comes_from_a_js_url_and_wasm_still_wins() {
    let s = scene(
        r#"<Script DEF="File" url='"lib/thing.js"'>
             <field name="out" type="SFFloat" accessType="outputOnly"/>
           </Script>
           <Script DEF="Both" url='"x.wasm"'><![CDATA[ecmascript: function initialize() { print('js ran'); }]]></Script>"#,
    );
    let mut asked = Vec::new();
    let js = JsHost::new(&s, |u| {
        asked.push(u.to_owned());
        Some(b"function initialize() { print('from file'); out = 2; }".to_vec())
    });
    assert_eq!(asked, ["lib/thing.js"]);
    assert_eq!(js.running(), 1, "the Wasm Script is not the JS host's");
    assert_eq!(js.log, ["File: from file"]);
}
