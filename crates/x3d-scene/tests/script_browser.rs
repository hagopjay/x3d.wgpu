//! Script Browser services that change the scene: createX3DFromString, addChildren / removeChildren,
//! addRootNode, and Browser.currentTime.
//!
//! Run with `cargo test -p x3d-scene --features ecmascript --test script_browser`.
#![cfg(feature = "ecmascript")]

use glam::Vec3;
use x3d_scene::ecmascript::JsHost;
use x3d_scene::{Scene, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

/// The draws a viewer would show now (every switch they sit behind is on).
fn shown(s: &Scene) -> Vec<String> {
    s.draws.iter().filter(|d| s.switched_on(&d.switches)).map(|d| d.mesh.label.clone()).collect()
}

const BUILDER: &str = r#"
<Transform DEF="Shelf" translation="5 0 0"><Shape><Box/></Shape></Transform>
<TimeSensor DEF="Clock" cycleInterval="1" loop="true"/>
<Script DEF="Builder">
  <field name="set_time" type="SFTime" accessType="inputOnly"/>
  <field name="shelf" type="SFNode" accessType="initializeOnly"><Transform USE="Shelf"/></field>
  <field name="stamp" type="SFTime" accessType="outputOnly"/>
  <![CDATA[ecmascript:
    var made = null, frames = 0;
    function set_time(t) {
      frames++;
      stamp = Browser.currentTime;
      if (frames == 1) {
        made = Browser.createX3DFromString("<Transform translation='0 2 0'><Shape><Sphere DEF='Made'/></Shape></Transform>");
        shelf.addChildren = made.rootNodes;
      } else if (frames == 3) {
        shelf.removeChildren = made.rootNodes;
      } else if (frames == 5) {
        shelf.addChildren = made.rootNodes;
      }
    }
  ]]>
</Script>
<ROUTE fromNode="Clock" fromField="time" toNode="Builder" toField="set_time"/>"#;

#[test]
fn created_nodes_go_under_a_transform_and_come_out_again() {
    let mut s = scene(BUILDER);
    let mut js = JsHost::new(&s, |_| None);
    assert_eq!(shown(&s).len(), 1);
    let c = s.advance_with(0.1, Some(&mut js));
    assert!(js.log.is_empty(), "{:?}", js.log);
    assert!(c.scene, "new draws: the renderer uploads again");
    assert_eq!(s.draws.len(), 2);
    assert_eq!(shown(&s).len(), 2);
    // Under the shelf: (5, 0, 0) + (0, 2, 0).
    let sphere = s.draws.iter().find(|d| d.mesh.label.contains("Sphere")).unwrap();
    assert!(sphere.transform.transform_point3(Vec3::ZERO).abs_diff_eq(Vec3::new(5.0, 2.0, 0.0), 1e-5));
    s.advance_with(0.2, Some(&mut js));
    let c = s.advance_with(0.3, Some(&mut js));
    assert!(c.switches && !c.scene, "removing hides it, nothing is uploaded");
    assert_eq!(shown(&s).len(), 1);
    s.advance_with(0.4, Some(&mut js));
    s.advance_with(0.5, Some(&mut js));
    assert_eq!(shown(&s).len(), 2, "added back");
    assert_eq!(s.draws.len(), 2, "the same draws, shown again");
}

#[test]
fn created_scenes_move_with_their_parent_and_keep_their_routes() {
    let mut s = scene(
        r#"<Transform DEF="Arm"><Shape><Box/></Shape></Transform>
        <PositionInterpolator DEF="Slide" key="0 1" keyValue="0 0 0, 10 0 0"/>
        <TimeSensor DEF="Clock" cycleInterval="10" loop="true"/>
        <ROUTE fromNode="Clock" fromField="fraction_changed" toNode="Slide" toField="set_fraction"/>
        <ROUTE fromNode="Slide" fromField="value_changed" toNode="Arm" toField="set_translation"/>
        <Script DEF="S">
          <field name="arm" type="SFNode" accessType="initializeOnly"><Transform USE="Arm"/></field>
          <![CDATA[ecmascript:
            function initialize() {
              var spin = Browser.createX3DFromString(
                "<Transform DEF='Spinner'><Shape><Cone/></Shape></Transform>" +
                "<TimeSensor DEF='T' cycleInterval='4' loop='true'/>" +
                "<OrientationInterpolator DEF='O' key='0 0.5 1' keyValue='0 1 0 0, 0 1 0 3.14159, 0 1 0 6.28318'/>" +
                "<ROUTE fromNode='T' fromField='fraction_changed' toNode='O' toField='set_fraction'/>" +
                "<ROUTE fromNode='O' fromField='value_changed' toNode='Spinner' toField='set_rotation'/>");
              arm.addChildren = spin.rootNodes;
            }
          ]]>
        </Script>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    s.advance_with(1.0, Some(&mut js));
    assert!(js.log.is_empty(), "{:?}", js.log);
    assert_eq!(s.draws.len(), 2);
    s.advance_with(2.0, Some(&mut js));
    let cone = s.draws.iter().find(|d| d.mesh.label.contains("Cone")).unwrap();
    // The arm slid to x = 2; the created spinner turned half way (its own ROUTEs run).
    assert!(cone.transform.transform_point3(Vec3::ZERO).abs_diff_eq(Vec3::new(2.0, 0.0, 0.0), 1e-4));
    assert!(cone.transform.transform_vector3(Vec3::X).abs_diff_eq(Vec3::NEG_X, 1e-3), "{}", cone.transform);
}

#[test]
fn root_nodes_and_current_time() {
    let mut s = scene(
        r#"<TimeSensor DEF="Clock" cycleInterval="1" loop="true"/>
        <Transform DEF="Out"><Shape><Box/></Shape></Transform>
        <Script DEF="S">
          <field name="set_time" type="SFTime" accessType="inputOnly"/>
          <field name="out" type="SFNode" accessType="initializeOnly"><Transform USE="Out"/></field>
          <![CDATA[ecmascript:
            var once = false;
            function set_time(t) {
              out.translation = new SFVec3f(Browser.currentTime - t, 0, 0);
              if (!once) {
                once = true;
                Browser.currentScene.addRootNode(Browser.createX3DFromString("<Shape><Cylinder/></Shape>").rootNodes[0]);
              }
            }
          ]]>
        </Script>
        <ROUTE fromNode="Clock" fromField="time" toNode="S" toField="set_time"/>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    s.advance_with(0.5, Some(&mut js));
    assert!(js.log.is_empty(), "{:?}", js.log);
    assert!(shown(&s).iter().any(|l| l.contains("Cylinder")));
    let out = s.draws.iter().find(|d| d.mesh.label.contains("Box")).unwrap();
    assert_eq!(out.transform.transform_point3(Vec3::ZERO), Vec3::ZERO, "currentTime is the event's timestamp");
}

#[test]
fn bad_x3d_is_reported_and_adds_nothing() {
    let mut s = scene(&BUILDER.replace("<Transform translation='0 2 0'>", "<Transform translation='0 2 0'"));
    let mut js = JsHost::new(&s, |_| None);
    s.advance_with(0.1, Some(&mut js));
    assert_eq!(s.draws.len(), 1);
    assert!(s.report.warnings.iter().any(|w| w.contains("createX3DFromString")), "{:?}", s.report.warnings);
}
