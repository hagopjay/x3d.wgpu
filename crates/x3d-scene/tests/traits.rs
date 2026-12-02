//! S3, traits: `x3d:Activatable/1`, `x3d:Damageable/1` and `x3d:Grabbable/1`
//! (see /traits/README.md). A trait is a signature (an `ExternProtoDeclare` in
//! /traits/registry.x3d) plus a conformance pack (/traits/NAME.test.json, the
//! Loom bridge's step format). The reference PROTOs are /traits/NAME.x3d.
//!
//! Witnesses:
//!   1. every reference PROTO matches its trait's signature;
//!   2. every pack passes here, on x3d.wgpu (Scripts in Wasm, through SAI `inject_with`).
//!      The same files pass in X_ITE 16.6.0 with the ECMAScript (traits/receipts/).
//!   3. Grabbable's body ROUTE really moves its box, and only the grabbed one.
//!
//! Controls:
//!   A. the inverted-clamp Damageable (traits/mutants/) fails its pack;
//!   B. a PROTO that claims Damageable with `health` as SFInt32 and no `isDead` fails the signature.
//!
//! Run with `cargo test -p x3d-scene --features wasm-script --test traits -- --nocapture`.
#![cfg(feature = "wasm-script")]
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use glam::Vec3;
use x3d_scene::proto::{trait_check, trait_signatures};
use x3d_scene::runtime::{AnimNode, Local, Target, Value};
use x3d_scene::script::{DEFAULT_BUDGET, ScriptRunner};
use x3d_scene::{Scene, parse_str};

fn traits_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../traits")
}

fn read(p: impl AsRef<Path>) -> String {
    std::fs::read_to_string(traits_dir().join(p)).unwrap()
}

/// What a replay found: steps judged, and what went wrong.
struct Verdict {
    judged: usize,
    skipped: usize,
    wrong: Vec<String>,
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
fn replay_on(xml: &str, dir: &Path, pack: &str) -> (Scene, Verdict) {
    let mut s = parse_str(xml).unwrap();
    let mut runner = ScriptRunner::new(&s, DEFAULT_BUDGET, |u| std::fs::read(dir.join(u)).ok());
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

fn replay(name: &str) -> (Scene, Verdict) {
    replay_on(&read(format!("{name}.x3d")), &traits_dir(), &read(format!("{name}.test.json")))
}

#[test]
fn every_reference_proto_matches_its_trait_signature() {
    let sigs = trait_signatures(&read("registry.x3d")).unwrap();
    assert_eq!(sigs.len(), 3, "three traits registered");
    for name in ["Activatable", "Damageable", "Grabbable"] {
        let found = trait_check(&sigs, &read(format!("{name}.x3d"))).unwrap();
        eprintln!("{name}.x3d: {found:?}");
        assert_eq!(found.len(), 1, "one PROTO claims one trait");
        assert_eq!(found[0].1, format!("x3d:{name}/1"));
        assert!(found[0].2.is_empty(), "{:?}", found[0].2);
    }
}

#[test]
fn every_conformance_pack_passes_on_x3d_wgpu() {
    for name in ["Activatable", "Damageable", "Grabbable"] {
        let (_, v) = replay(name);
        eprintln!("{name}: {} steps judged, {} wrong, {} not run", v.judged, v.wrong.len(), v.skipped);
        assert!(v.wrong.is_empty(), "{name}: {:#?}", v.wrong);
        assert_eq!(v.skipped, 0, "every step is one this runtime can take");
    }
}

#[test]
fn grabbable_moves_its_box_through_the_body_route_and_only_the_grabbed_one() {
    let (s, _) = replay("Grabbable");
    let boxes: Vec<[f32; 3]> = s
        .animation
        .names
        .iter()
        .enumerate()
        .filter(|(_, n)| n.ends_with("Body"))
        .map(|(i, _)| {
            let Some(AnimNode::Target(Target::Transform { nodes, .. })) = s.animation.nodes.get(i) else { panic!() };
            let Local::Trs(t) = &s.nodes[nodes[0] as usize].local else { panic!() };
            t.translation.to_array()
        })
        .collect();
    eprintln!("Grabbable boxes after the pack: {boxes:?}");
    assert_eq!(boxes, vec![[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], "G1 moved to its one grabbed moveTo; G2 never moved");
}

#[test]
fn control_a_the_inverted_clamp_mutant_fails_the_damageable_pack() {
    let dir = traits_dir().join("mutants");
    let xml = std::fs::read_to_string(dir.join("Damageable-inverted-clamp.x3d")).unwrap();
    let (_, v) = replay_on(&xml, &dir, &read("Damageable.test.json"));
    eprintln!("mutant: {} wrong of {} judged; first: {:?}", v.wrong.len(), v.judged, v.wrong.first());
    assert!(v.wrong.iter().any(|w| w.starts_with("step 7:")), "the first heal over the max is caught: {:#?}", v.wrong);
}

#[test]
fn control_b_a_proto_that_breaks_the_signature_is_reported() {
    let sigs = trait_signatures(&read("registry.x3d")).unwrap();
    let bad = read("Damageable.x3d")
        .replace(
            r#"<field name="health" type="SFFloat" accessType="outputOnly"/>
        <field name="isDead" type="SFBool" accessType="outputOnly"/>
      </ProtoInterface>"#,
            r#"<field name="health" type="SFInt32" accessType="outputOnly"/>
      </ProtoInterface>"#,
        )
        .replace("x3d:Damageable/1", "x3d:Damageable/1 x3d:Flammable/1");
    let found = trait_check(&sigs, &bad).unwrap();
    eprintln!("broken signature: {found:?}");
    let damageable = &found.iter().find(|f| f.1 == "x3d:Damageable/1").unwrap().2;
    assert!(damageable.iter().any(|p| p == "health is SFInt32, the trait says SFFloat"), "{damageable:?}");
    assert!(damageable.iter().any(|p| p == "isDead is missing"), "{damageable:?}");
    let unknown = &found.iter().find(|f| f.1 == "x3d:Flammable/1").unwrap().2;
    assert_eq!(unknown, &vec!["no trait x3d:Flammable/1 in the registry".to_owned()]);
}
