//! Inline at run time (19775-1 9.4.2), IMPORT (9.2.5) and LoadSensor (9.4.3): content that comes and goes
//! while the scene runs. See `crate::inline`.

use std::path::PathBuf;

use x3d_scene::runtime::Value;
use x3d_scene::{LoadOptions, Scene, parse_str_in};

/// A fresh folder holding `files`.
fn folder(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("x3d-inline-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (f, text) in files {
        std::fs::write(dir.join(f), text).unwrap();
    }
    dir
}

fn trigger_file(key: i32) -> String {
    format!(
        "<X3D><Scene><IntegerTrigger DEF='T' integerKey='{key}'/><EXPORT localDEF='T' AS='E'/></Scene></X3D>"
    )
}

fn scene(dir: &std::path::Path, body: &str) -> Scene {
    parse_str_in(&format!("<X3D><Scene>{body}</Scene></X3D>"), dir, &LoadOptions::default()).unwrap()
}

/// The value `def.field` was sent with in `events`, if it was.
fn sent(events: &[(String, String, Value)], def: &str, field: &str) -> Option<Value> {
    events.iter().find(|(d, f, _)| d == def && f == field).map(|e| e.2)
}

const ROUTED: &str = "
    <Inline DEF='I' url='\"a.x3d\"'/>
    <IMPORT inlineDEF='I' importedDEF='E' AS='IT'/>
    <BooleanFilter DEF='F'/><IntegerTrigger DEF='R' integerKey='-1'/><IntegerTrigger DEF='K'/>
    <ROUTE fromNode='F' fromField='inputTrue' toNode='IT' toField='set_boolean'/>
    <ROUTE fromNode='IT' fromField='triggerValue' toNode='R' toField='set_integerKey'/>
    <ROUTE fromNode='K' fromField='integerKey_changed' toNode='IT' toField='set_integerKey'/>";

#[test]
fn events_route_through_an_import_and_content_keeps_state_until_unloaded() {
    let dir = folder("import", &[("a.x3d", &trigger_file(31)), ("b.x3d", &trigger_file(22))]);
    let mut s = scene(&dir, ROUTED);
    let fire = |s: &mut Scene, t: f64| sent(&s.inject("F", "set_boolean", Value::Bool(true), t), "R", "integerKey");
    // The loaded file's trigger answers a TRUE with its integerKey.
    assert_eq!(fire(&mut s, 1.0), Some(Value::Int(31)));
    // The main scene sets the key on the imported node; it stays.
    assert_eq!(sent(&s.inject("K", "set_integerKey", Value::Int(90), 2.0), "R", "integerKey"), Some(Value::Int(90)));
    assert_eq!(fire(&mut s, 3.0), Some(Value::Int(90)));
    // Unloaded: load is echoed, and from the next cascade nothing reaches the file's nodes.
    let e = s.inject("I", "load", Value::Bool(false), 4.0);
    assert_eq!(sent(&e, "I", "load"), Some(Value::Bool(false)));
    assert_eq!(fire(&mut s, 5.0), None);
    // Loaded again: read from its file, so the key set before is gone.
    s.inject("I", "load", Value::Bool(true), 6.0);
    assert_eq!(fire(&mut s, 7.0), Some(Value::Int(31)));
    // A new url while loaded swaps the content.
    let url = s.animation.pool.string("b.x3d");
    s.inject("I", "url", url, 8.0);
    assert_eq!(fire(&mut s, 9.0), Some(Value::Int(22)));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn an_inline_with_load_false_is_not_loaded_until_asked() {
    let dir = folder("deferred", &[("a.x3d", &trigger_file(31))]);
    let mut s = scene(&dir, &ROUTED.replace("url='\"a.x3d\"'", "url='\"a.x3d\"' load='false'"));
    assert_eq!(s.initial_value("I", "load"), Some(Value::Bool(false)));
    assert_eq!(sent(&s.inject("F", "set_boolean", Value::Bool(true), 1.0), "R", "integerKey"), None);
    s.inject("I", "load", Value::Bool(true), 2.0);
    assert_eq!(sent(&s.inject("F", "set_boolean", Value::Bool(true), 3.0), "R", "integerKey"), Some(Value::Int(31)));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn load_sensors_report_what_loaded_and_wait_for_children_not_asked_to_load() {
    let group = "<X3D><Scene><Group/></Scene></X3D>";
    let dir = folder("sensor", &[("ok.x3d", group)]);
    let mut s = scene(
        &dir,
        "<Inline DEF='I0' url='\"ok.x3d\"'/><Inline DEF='I1' url='\"ok.x3d\"' load='false'/>\
         <Inline DEF='I2' url='\"missing.x3d\"'/>\
         <LoadSensor DEF='S0'><Inline USE='I0'/></LoadSensor>\
         <LoadSensor DEF='S1'><Inline USE='I1'/></LoadSensor>\
         <LoadSensor DEF='S2'><Inline USE='I0'/><Inline USE='I1'/></LoadSensor>\
         <LoadSensor DEF='S3'><Inline USE='I2'/></LoadSensor>",
    );
    let first = s.inject("", "", Value::Bool(true), 0.0);
    // Already loaded: isLoaded, progress 1 and loadTime at the first cascade.
    assert_eq!(sent(&first, "S0", "isLoaded"), Some(Value::Bool(true)));
    assert_eq!(sent(&first, "S0", "progress"), Some(Value::Float(1.0)));
    assert!(sent(&first, "S0", "loadTime").is_some());
    // A child with load FALSE holds the outcome back.
    assert!(first.iter().all(|(d, ..)| d != "S1" && d != "S2"), "{first:?}");
    // A child that failed: isLoaded FALSE, no loadTime.
    assert_eq!(sent(&first, "S3", "isLoaded"), Some(Value::Bool(false)));
    assert!(sent(&first, "S3", "loadTime").is_none());
    // Loading I1 completes S1 and S2 at the next cascade.
    s.inject("I1", "load", Value::Bool(true), 1.0);
    let next = s.inject("", "", Value::Bool(true), 1.5);
    for d in ["S1", "S2"] {
        assert_eq!(sent(&next, d, "isLoaded"), Some(Value::Bool(true)), "{d}: {next:?}");
    }
    assert!(next.iter().all(|(d, ..)| d != "S0"), "S0 watches nothing that changed: {next:?}");
    // Unloading is no loading: nothing is reported.
    s.inject("I1", "load", Value::Bool(false), 2.0);
    let after = s.inject("", "", Value::Bool(true), 2.5);
    assert!(after.iter().all(|(d, ..)| !d.starts_with('S')), "{after:?}");
    let _ = std::fs::remove_dir_all(dir);
}
