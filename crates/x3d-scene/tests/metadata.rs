//! Metadata value nodes as event nodes (19775-1 4.4.2.2, 7.2.4.3): `value` is inputOutput.

use x3d_scene::runtime::{List, Value};
use x3d_scene::{Scene, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

fn list(s: &Scene, v: Value) -> List {
    s.animation.pool.get(v).cloned().expect("a list value")
}

const ROUTED: &str = "
    <WorldInfo>
      <MetadataSet containerField='metadata'>
        <MetadataDouble DEF='M' containerField='value' value='4.625'/>
        <MetadataDouble DEF='R' containerField='value' value='1 2 3'/>
      </MetadataSet>
    </WorldInfo>
    <ROUTE fromNode='M' fromField='value_changed' toNode='R' toField='set_value'/>";

#[test]
fn a_metadata_value_starts_as_the_file_gives_it() {
    let mut s = scene(ROUTED);
    let v = s.initial_value("R", "value").unwrap();
    assert_eq!(list(&s, v), List::Time(vec![1.0, 2.0, 3.0]));
}

#[test]
fn set_value_is_stored_echoed_and_routed_in_full_double_precision() {
    let mut s = scene(ROUTED);
    // Past f32 precision: a float list would round this to 11341580.
    let sent = s.animation.pool.list(List::Time(vec![11_341_579.625]));
    let events = s.inject("M", "set_value", sent, 1.0);
    let of = |def: &str| events.iter().find(|(d, f, _)| d == def && f == "value").map(|e| e.2);
    let want = List::Time(vec![11_341_579.625]);
    assert_eq!(list(&s, of("M").expect("M echoes")), want);
    assert_eq!(list(&s, of("R").expect("the route sets R")), want);
}

#[test]
fn a_float_list_is_taken_by_a_double_node_and_a_lone_value_by_a_float_node() {
    let mut s = scene("<MetadataFloat DEF='F' value='0'/><MetadataDouble DEF='D' value='0'/>");
    let floats = s.animation.pool.list(List::Float(vec![1.5, 2.5]));
    let e = s.inject("D", "set_value", floats, 1.0);
    assert_eq!(list(&s, e.iter().find(|x| x.0 == "D").unwrap().2), List::Time(vec![1.5, 2.5]));
    let e = s.inject("F", "set_value", Value::Float(7.0), 2.0);
    assert_eq!(list(&s, e.iter().find(|x| x.0 == "F").unwrap().2), List::Float(vec![7.0]));
}
