//! Scripts that reach the scene: SFNode / MFNode fields (read a node's fields, write them as
//! `directOutput` does) and MF events in and out.
//!
//! Run with `cargo test -p x3d-scene --features ecmascript --test script_scene`.
#![cfg(feature = "ecmascript")]

use glam::Vec3;
use x3d_scene::ecmascript::JsHost;
use x3d_scene::runtime::{AnimNode, Local, Target};
use x3d_scene::{Scene, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

fn translation(s: &Scene, def: &str) -> Vec3 {
    let Some(AnimNode::Target(Target::Transform { nodes, .. })) = s.anim_node(def) else { panic!("{def}") };
    let Local::Trs(t) = s.nodes[nodes[0] as usize].local else { panic!() };
    t.translation
}

#[test]
fn a_script_moves_a_node_it_holds_without_a_route() {
    let mut s = scene(
        r#"<TimeSensor DEF="Clock" cycleInterval="4" loop="true"/>
        <Transform DEF="Ball"><Shape><Sphere/></Shape></Transform>
        <Script DEF="Mover" directOutput="true">
          <field name="set_fraction" type="SFFloat" accessType="inputOnly"/>
          <field name="ball" type="SFNode" accessType="initializeOnly"><Transform USE="Ball"/></field>
          <![CDATA[ecmascript:
            function set_fraction(f) { ball.translation = new SFVec3f(f * 4, 0, 0); }
          ]]>
        </Script>
        <ROUTE fromNode="Clock" fromField="fraction_changed" toNode="Mover" toField="set_fraction"/>"#,
    );
    assert!(s.report.approximated.iter().all(|a| !a.0.contains("SFNode")), "{}", s.report);
    let mut js = JsHost::new(&s, |_| None);
    s.advance_with(1.0, Some(&mut js));
    assert!(translation(&s, "Ball").distance(Vec3::new(1.0, 0.0, 0.0)) < 1e-4, "{}", translation(&s, "Ball"));
    assert!(js.log.is_empty(), "{:?}", js.log);
}

#[test]
fn reading_then_changing_in_place_writes_back() {
    let mut s = scene(
        r#"<TimeSensor DEF="Clock" cycleInterval="1" loop="true"/>
        <Transform DEF="Ball" translation="1 2 3"><Shape><Sphere/></Shape></Transform>
        <Script DEF="Step">
          <field name="set_time" type="SFTime" accessType="inputOnly"/>
          <field name="ball" type="SFNode" accessType="initializeOnly"><Transform USE="Ball"/></field>
          <![CDATA[ecmascript:
            function set_time() { ball.translation.y += 1; print(ball.getNodeName(), ball.getNodeTypeName()); }
          ]]>
        </Script>
        <ROUTE fromNode="Clock" fromField="time" toNode="Step" toField="set_time"/>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    s.advance_with(0.1, Some(&mut js));
    s.advance_with(0.2, Some(&mut js));
    assert!(translation(&s, "Ball").distance(Vec3::new(1.0, 4.0, 3.0)) < 1e-4, "{}", translation(&s, "Ball"));
    assert_eq!(js.log, ["Step: Ball Transform", "Step: Ball Transform"]);
}

#[test]
fn a_shape_reaches_its_material_and_initialize_writes_too() {
    let mut s = scene(
        r#"<Shape DEF="Box1"><Appearance><Material DEF="Paint" diffuseColor="0.2 0.2 0.2"/></Appearance><Box/></Shape>
        <Script DEF="Tint">
          <field name="shape" type="SFNode" accessType="initializeOnly"><Shape USE="Box1"/></field>
          <![CDATA[ecmascript:
            function initialize() {
              var m = shape.appearance.material;
              print(m.diffuseColor.r.toFixed(1));
              m.diffuseColor = new SFColor(1, 0.5, 0);
            }
          ]]>
        </Script>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    assert_eq!(js.log, ["Tint: 0.2"]);
    s.advance_with(0.0, Some(&mut js));
    let m = s.materials.iter().find(|m| (m.diffuse - Vec3::new(1.0, 0.5, 0.0)).length() < 1e-4);
    assert!(m.is_some(), "{:?}", s.materials.iter().map(|m| m.diffuse).collect::<Vec<_>>());
}

#[test]
fn mf_node_fields_hold_several_nodes() {
    let mut s = scene(
        r#"<TimeSensor DEF="Clock" cycleInterval="1" loop="true"/>
        <Transform DEF="A"><Shape><Box/></Shape></Transform>
        <Transform DEF="B"><Shape><Box/></Shape></Transform>
        <Script DEF="Spread">
          <field name="set_time" type="SFTime" accessType="inputOnly"/>
          <field name="items" type="MFNode" accessType="initializeOnly"><Transform USE="A"/><Transform USE="B"/></field>
          <![CDATA[ecmascript:
            function set_time() {
              for (var i = 0; i < items.length; i++) items[i].translation = new SFVec3f(0, 0, -i * 2);
            }
          ]]>
        </Script>
        <ROUTE fromNode="Clock" fromField="time" toNode="Spread" toField="set_time"/>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    s.advance_with(0.5, Some(&mut js));
    assert_eq!(translation(&s, "A"), Vec3::ZERO);
    assert_eq!(translation(&s, "B"), Vec3::new(0.0, 0.0, -2.0));
    assert!(js.log.is_empty(), "{:?}", js.log);
}

#[test]
fn mf_events_go_out_and_come_in() {
    let mut s = scene(
        r#"<TimeSensor DEF="Clock" cycleInterval="1" loop="true"/>
        <Shape><IndexedFaceSet coordIndex="0 1 2 -1"><Coordinate DEF="Tri" point="0 0 0 1 0 0 0 1 0"/></IndexedFaceSet></Shape>
        <Shape><Text DEF="Label" string='"before"'/></Shape>
        <Script DEF="Maker">
          <field name="set_fraction" type="SFFloat" accessType="inputOnly"/>
          <field name="points" type="MFVec3f" accessType="outputOnly"/>
          <field name="lines" type="MFString" accessType="outputOnly"/>
          <field name="sizes" type="MFFloat" accessType="outputOnly"/>
          <![CDATA[ecmascript:
            function set_fraction(f) {
              points = new MFVec3f(new SFVec3f(0, 0, 0), new SFVec3f(2, 0, 0), new SFVec3f(0, 2, 0));
              lines = new MFString("one", "two");
              sizes = new MFFloat(1.5, 2.5, 3.5);
            }
          ]]>
        </Script>
        <Script DEF="Taker">
          <field name="set_sizes" type="MFFloat" accessType="inputOnly"/>
          <![CDATA[ecmascript:
            function set_sizes(v) { print(v.length, v[2]); }
          ]]>
        </Script>
        <ROUTE fromNode="Clock" fromField="fraction_changed" toNode="Maker" toField="set_fraction"/>
        <ROUTE fromNode="Maker" fromField="points" toNode="Tri" toField="point"/>
        <ROUTE fromNode="Maker" fromField="lines" toNode="Label" toField="string"/>
        <ROUTE fromNode="Maker" fromField="sizes" toNode="Taker" toField="set_sizes"/>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    let changes = s.advance_with(0.25, Some(&mut js));
    assert!(changes.morphs, "{changes:?}");
    assert_eq!(js.log, ["Taker: 3 3.5"]);
    let Some(AnimNode::Target(Target::Text { layout, .. })) = s.anim_node("Label") else { panic!() };
    assert_eq!(layout.strings, ["one", "two"]);
    let Some(AnimNode::Target(Target::Coordinate(m))) = s.anim_node("Tri") else { panic!() };
    assert_eq!(s.morphs[*m as usize].points[1], Vec3::new(2.0, 0.0, 0.0));
}

#[test]
fn a_script_reads_coordinates_and_text_through_nodes() {
    let mut s = scene(
        r#"<Shape><IndexedFaceSet coordIndex="0 1 2 -1"><Coordinate DEF="Tri" point="0 0 0 1 0 0 0 1 0"/></IndexedFaceSet></Shape>
        <Shape><Text DEF="Label" string='"a" "b"'/></Shape>
        <Script DEF="Look">
          <field name="tri" type="SFNode" accessType="initializeOnly"><Coordinate USE="Tri"/></field>
          <field name="label" type="SFNode" accessType="initializeOnly"><Text USE="Label"/></field>
          <![CDATA[ecmascript:
            function initialize() {
              print(tri.point.length, tri.point[1].x, label.string.join("+"));
              var p = tri.point;
              p[1] = new SFVec3f(3, 0, 0);
              tri.point = p;
              label.string = new MFString("changed");
            }
          ]]>
        </Script>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    assert_eq!(js.log, ["Look: 3 1 a+b"]);
    s.advance_with(0.0, Some(&mut js));
    let Some(AnimNode::Target(Target::Coordinate(m))) = s.anim_node("Tri") else { panic!() };
    assert_eq!(s.morphs[*m as usize].points[1], Vec3::new(3.0, 0.0, 0.0));
    let Some(AnimNode::Target(Target::Text { layout, .. })) = s.anim_node("Label") else { panic!() };
    assert_eq!(layout.strings, ["changed"]);
}
