//! S5, smart-asset GLB: traits/packed/NAME.glb (written by tools/x3d_pack.py) carries the
//! X3D source and its Wasm. x3d.wgpu reads the GLB alone, with no other files, and the
//! trait's conformance pack passes on what it carries.
//!
//! Controls (each must be refused):
//!   A. one byte flipped inside the gzipped source;
//!   B. one byte flipped inside a packed Wasm script.
//! The provenance controls (an edit repacked consistently is "stale"; a swapped script
//! differs from the pack step's record) run in tools/x3d_pack_check.py.
//!
//! Run with `cargo test -p x3d-scene --features wasm-script,smart-asset --test smart_asset -- --nocapture`.
#![cfg(all(feature = "wasm-script", feature = "smart-asset"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::{Path, PathBuf};

use x3d_scene::smart::read_glb;

fn traits_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../traits")
}

fn glb(name: &str) -> Vec<u8> {
    std::fs::read(traits_dir().join(format!("packed/{name}.glb"))).unwrap()
}

#[test]
fn every_packed_trait_runs_from_its_glb_alone_and_passes_its_pack() {
    for name in ["Activatable", "Damageable", "Grabbable"] {
        let a = read_glb(&glb(name)).unwrap();
        let original = std::fs::read_to_string(traits_dir().join(format!("{name}.x3d"))).unwrap();
        // The packed source is the original plus the x3dprov record in <head>.
        assert!(a.source.contains("x3dprov.step.1"), "{name}: carries its provenance record");
        let body = |s: &str| s[s.find("</head>").unwrap()..].to_owned();
        assert_eq!(body(&a.source), body(&original), "{name}: the scene is the original");
        let pack = std::fs::read_to_string(traits_dir().join(format!("{name}.test.json"))).unwrap();
        let (_, v) = common::replay_on(&a.source, |u| a.script(u), &pack);
        eprintln!(
            "{name}.glb: {} bytes, scripts {:?}; pack {} judged, {} wrong",
            glb(name).len(),
            a.scripts.iter().map(|(u, b)| (u.as_str(), b.len())).collect::<Vec<_>>(),
            v.judged,
            v.wrong.len()
        );
        assert!(v.wrong.is_empty(), "{name}: {:#?}", v.wrong);
        assert!(v.judged > 0);
    }
}

/// Where a bufferView of the packed file lives in the GLB (offset into the whole file, length).
fn view_span(bytes: &[u8], ext: &str) -> (usize, usize) {
    let jl = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let g: serde_json::Value = serde_json::from_slice(&bytes[20..20 + jl]).unwrap();
    let i = match ext {
        "source" => g["extensions"]["EXT_x3d_source"]["bufferView"].as_u64().unwrap(),
        _ => g["extensions"]["EXT_x3d_script"]["scripts"][0]["bufferView"].as_u64().unwrap(),
    } as usize;
    let v = &g["bufferViews"][i];
    (20 + jl + 8 + v["byteOffset"].as_u64().unwrap() as usize, v["byteLength"].as_u64().unwrap() as usize)
}

#[test]
fn control_a_a_flipped_byte_in_the_source_is_refused() {
    let mut b = glb("Damageable");
    let (at, len) = view_span(&b, "source");
    b[at + len / 2] ^= 0x01;
    let e = read_glb(&b).unwrap_err();
    eprintln!("source byte flipped: {e}");
    assert!(e.starts_with("EXT_x3d_source"), "{e}");
}

#[test]
fn control_b_a_flipped_byte_in_a_script_is_refused() {
    let mut b = glb("Damageable");
    let (at, len) = view_span(&b, "script");
    b[at + len / 2] ^= 0x01;
    let e = read_glb(&b).unwrap_err();
    eprintln!("script byte flipped: {e}");
    assert_eq!(e, "EXT_x3d_script damageable.wasm: sha256 or length differs from the declared value");
}
