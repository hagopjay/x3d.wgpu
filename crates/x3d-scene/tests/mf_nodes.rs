//! Nodes that send whole arrays: NormalInterpolator, CoordinateInterpolator2D, and the MF followers
//! (CoordinateChaser/Damper, TexCoordChaser2D/Damper2D).

use glam::{Vec2, Vec3, Vec4};
use x3d_scene::follow::Fv;
use x3d_scene::runtime::{AnimNode, Behaviour, List, Target, Value};
use x3d_scene::{Scene, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

fn points(s: &Scene, def: &str) -> Vec<Vec3> {
    let Some(AnimNode::Target(Target::Coordinate(m))) = s.anim_node(def) else { panic!("{def}") };
    s.morphs[*m as usize].points.clone()
}

/// What `def` first sent on `value_changed` when `field` got `value` at `t` (the clock ticks after).
fn sent(s: &mut Scene, def: &str, field: &str, value: Value, t: f64) -> Option<List> {
    let events = s.inject(def, field, value, t);
    let v = events.iter().find(|(n, f, _)| n == def && f == "value").map(|e| e.2)?;
    s.animation.pool.get(v).cloned()
}

fn follower_values(s: &Scene, def: &str) -> Vec<Vec4> {
    let Some(AnimNode::Behaviour(Behaviour::MfFollower(f))) = s.anim_node(def) else { panic!("{def}") };
    f.values()
        .into_iter()
        .map(|v| match v {
            Fv::Lin(v) => v,
            _ => panic!(),
        })
        .collect()
}

const TRI: &str = r#"<Shape><IndexedFaceSet coordIndex="0 1 2 -1"><Coordinate DEF="Tri" point="0 0 0 1 0 0 0 1 0"/></IndexedFaceSet></Shape>"#;

#[test]
fn the_new_nodes_load_without_reports() {
    let s = scene(&format!(
        r#"{TRI}
        <NormalInterpolator DEF="N" key="0 1" keyValue="0 0 1 1 0 0"/>
        <CoordinateInterpolator2D DEF="C2" key="0 1" keyValue="0 0 1 1 2 2 3 3"/>
        <CoordinateDamper DEF="CD"/><CoordinateChaser DEF="CC"/><TexCoordChaser2D DEF="TC"/><TexCoordDamper2D DEF="TD"/>
        <ROUTE fromNode="CD" fromField="value_changed" toNode="Tri" toField="point"/>"#
    ));
    assert!(s.report.ignored.is_empty(), "{}", s.report);
}

#[test]
fn a_normal_interpolator_turns_along_the_great_circle() {
    let mut s = scene(
        r#"<TimeSensor DEF="Clock" cycleInterval="1" loop="true"/>
        <NormalInterpolator DEF="N" key="0 1" keyValue="0 0 1  0 1 0   1 0 0  0 1 0"/>
        <ROUTE fromNode="Clock" fromField="fraction_changed" toNode="N" toField="set_fraction"/>"#,
    );
    let Some(List::Vec3(v)) = sent(&mut s, "N", "set_fraction", Value::Float(0.5), 0.0) else { panic!() };
    let h = std::f32::consts::FRAC_1_SQRT_2;
    assert!(v[0].distance(Vec3::new(h, 0.0, h)) < 1e-4, "{v:?}");
    assert!(v[1].distance(Vec3::Y) < 1e-4, "{v:?}");
}

#[test]
fn a_coordinate_interpolator_2d_sends_points() {
    let mut s = scene(
        r#"<TimeSensor DEF="Clock" cycleInterval="1" loop="true"/>
        <CoordinateInterpolator2D DEF="C" key="0 1" keyValue="0 0 2 2  4 0 6 2"/>
        <ROUTE fromNode="Clock" fromField="fraction_changed" toNode="C" toField="set_fraction"/>"#,
    );
    let Some(List::Vec2(v)) = sent(&mut s, "C", "set_fraction", Value::Float(0.25), 0.0) else { panic!() };
    assert_eq!(v, [Vec2::new(1.0, 0.0), Vec2::new(3.0, 2.0)]);
}

#[test]
fn a_coordinate_damper_glides_a_mesh_to_new_points() {
    let mut s = scene(&format!(
        r#"{TRI}
        <CoordinateDamper DEF="Glide" tau="0.2" order="1" initialValue="0 0 0 1 0 0 0 1 0" initialDestination="0 0 0 1 0 0 0 1 0"/>
        <ROUTE fromNode="Glide" fromField="value_changed" toNode="Tri" toField="set_point"/>"#
    ));
    // A new destination (as a Script or another node would send it).
    let dest = s.animation.pool.list(List::Vec3(vec![Vec3::ZERO, Vec3::new(3.0, 0.0, 0.0), Vec3::new(0.0, 3.0, 0.0)]));
    s.inject("Glide", "set_destination", dest, 0.0);
    s.advance_to(0.2);
    let mid = points(&s, "Tri");
    assert!(mid[1].x > 1.5 && mid[1].x < 3.0, "{mid:?}");
    s.advance_to(3.0);
    let end = points(&s, "Tri");
    assert!(end[1].distance(Vec3::new(3.0, 0.0, 0.0)) < 1e-2, "{end:?}");
}

#[test]
fn a_tex_coord_chaser_arrives_in_its_duration() {
    let mut s = scene(
        r#"<TexCoordChaser2D DEF="T" duration="1" initialValue="0 0 1 1" initialDestination="0 0 1 1"/>
        <Script DEF="S"><field name="set_tc" type="MFVec2f" accessType="inputOnly"/></Script>
        <ROUTE fromNode="T" fromField="value_changed" toNode="S" toField="set_tc"/>"#,
    );
    let dest = s.animation.pool.list(List::Vec2(vec![Vec2::new(1.0, 0.0), Vec2::new(2.0, 1.0)]));
    s.inject("T", "set_destination", dest, 0.0);
    s.advance(0.5);
    let v = follower_values(&s, "T");
    assert!((v[0].x - 0.5).abs() < 0.05, "{v:?}");
    s.advance(1.5);
    assert_eq!(follower_values(&s, "T"), [Vec4::new(1.0, 0.0, 0.0, 0.0), Vec4::new(2.0, 1.0, 0.0, 0.0)]);
}
