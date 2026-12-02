//! A probe, not a gate: load every file listed in `$X3D_CORPUS` (one path per
//! line) and print what it drew. Run it before and after a loader change and diff.
//! `X3D_CORPUS=list.txt cargo test -p x3d-scene --test corpus_probe -- --ignored --nocapture`
#![allow(clippy::unwrap_used)]

#[test]
#[ignore = "needs $X3D_CORPUS"]
fn corpus_probe() {
    let Ok(list) = std::env::var("X3D_CORPUS") else { return };
    for path in std::fs::read_to_string(list).unwrap().lines().filter(|l| !l.trim().is_empty()) {
        match x3d_scene::load(path) {
            Ok(s) => println!(
                "PROBE\t{path}\tdraws={}\ttris={}\troutes={}\twarnings={}\tunsupported={:?}",
                s.draws.len(),
                s.report.stats.triangles,
                s.report.stats.routes,
                s.report.warnings.len(),
                s.report.unsupported.keys().collect::<Vec<_>>()
            ),
            Err(e) => println!("PROBE\t{path}\terror={e}"),
        }
    }
}
