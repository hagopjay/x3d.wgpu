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

use x3d_scene::Scene;
use x3d_scene::proto::{trait_check, trait_signatures};
use x3d_scene::runtime::{AnimNode, Local, Target};

fn traits_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../traits")
}

fn read(p: impl AsRef<Path>) -> String {
    std::fs::read_to_string(traits_dir().join(p)).unwrap()
}

mod common;
use common::{Verdict, replay_on};

fn replay(name: &str) -> (Scene, Verdict) {
    let dir = traits_dir();
    replay_on(&read(format!("{name}.x3d")), |u| std::fs::read(dir.join(u)).ok(), &read(format!("{name}.test.json")))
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
    let (_, v) = replay_on(&xml, |u| std::fs::read(dir.join(u)).ok(), &read("Damageable.test.json"));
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
