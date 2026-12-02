//! Shared by tests/traits.rs and tests/smart_asset.rs: replay a trait conformance pack
//! (the Loom bridge step format) on x3d.wgpu, through SAI `inject_with` and the Wasm host.
#![allow(dead_code)]

use glam::Vec3;
use x3d_scene::runtime::Value;
use x3d_scene::script::{DEFAULT_BUDGET, ScriptRunner};
use x3d_scene::{Scene, parse_str};

/// What a replay found: steps judged, and what went wrong.
pub struct Verdict {
    pub judged: usize,
    pub skipped: usize,
    pub wrong: Vec<String>,
}

fn value_of(v: &serde_json::Value) -> Value {
    match v {
        serde_json::Value::Bool(b) => Value::Bool(*b),
        serde_json::Value::Number(n) => Value::Float(n.as_f64().unwrap() as f32),
        serde_json::Value::Array(a) if a.len() == 3 => {
            let f = |i: usize| a[i].as_f64().unwrap() as f32;
            Value::Vec3(Vec3::new(f(0), f(1), f(2)))
        }
        other => panic!("no value for {other}"),
    }
}

fn same(a: Value, b: Value) -> bool {
    match (a, b) {
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Float(x), Value::Float(y)) => (x - y).abs() <= 1e-5,
        (Value::Vec3(x), Value::Vec3(y)) => (x - y).abs().max_element() <= 1e-5,
        _ => false,
    }
}

/// Load `xml` (Script urls resolve against `dir`), and replay a pack through SAI
/// with the Wasm host. `event` = exactly one event with that value since the last
/// `set`; `noevent` = none. `wait`/`settle` need no time here.
pub fn replay_on(xml: &str, load: impl FnMut(&str) -> Option<Vec<u8>>, pack: &str) -> (Scene, Verdict) {
    let mut s = parse_str(xml).unwrap();
    let mut runner = ScriptRunner::new(&s, DEFAULT_BUDGET, load);
    let pack: serde_json::Value = serde_json::from_str(pack).unwrap();
    let (mut v, mut t) = (Verdict { judged: 0, skipped: 0, wrong: Vec::new() }, 0.0);
    let mut since: Vec<(String, String, Value)> = Vec::new();
    for (i, step) in pack["steps"].as_array().unwrap().iter().enumerate() {
        let n = i + 1;
        let on = |since: &[(String, String, Value)], d: &str, f: &str| -> Vec<Value> {
            let ends = s.interface(d, f);
            since.iter().filter(|(sd, sf, _)| ends.iter().any(|(ed, ef)| ed == sd && ef == sf)).map(|e| e.2).collect()
        };
        if let Some(set) = step.get("set") {
            t += 0.1;
            since = s.inject_with(
                set[0].as_str().unwrap(),
                set[1].as_str().unwrap(),
                value_of(&set[2]),
                t,
                Some(&mut runner),
            );
        } else if let Some(ev) = step.get("event") {
            let (d, f, want) = (ev[0].as_str().unwrap(), ev[1].as_str().unwrap(), value_of(&ev[2]));
            let got = on(&since, d, f);
            if got.len() != 1 || !same(got[0], want) {
                v.wrong.push(format!("step {n}: {d}.{f} sent {got:?}, expected one {want:?}"));
            }
            v.judged += 1;
        } else if let Some(ev) = step.get("noevent") {
            let (d, f) = (ev[0].as_str().unwrap(), ev[1].as_str().unwrap());
            let got = on(&since, d, f);
            if !got.is_empty() {
                v.wrong.push(format!("step {n}: {d}.{f} sent {got:?}, expected nothing"));
            }
            v.judged += 1;
        } else if step.get("wait").is_some() || step.get("settle").is_some() {
            // time passes; nothing to judge
        } else {
            v.skipped += 1;
        }
    }
    assert!(runner.receipt.lines.is_empty(), "nothing refused or stopped: {:?}", runner.receipt.lines);
    (s, v)
}
