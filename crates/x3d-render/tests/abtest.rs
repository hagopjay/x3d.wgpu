//! `x3d-view abtest` on a real GPU: both sides measured, the picture diff sees what a feature
//! changes (and that a no-op changes nothing), and every report format carries the samples.

use x3d_render::abtest::{self, AbReport};
use x3d_render::{Gpu, Shot};

fn gpu() -> Option<Gpu> {
    x3d_render::validation::install("warn");
    match Gpu::headless(x3d_render::Backend::Auto) {
        Ok(g) => Some(g),
        Err(e) if std::env::var_os("X3D_REQUIRE_GPU").is_some() => {
            panic!("X3D_REQUIRE_GPU is set but there is no adapter: {e}")
        }
        Err(e) => {
            eprintln!("SKIPPED (no adapter): {e}");
            None
        }
    }
}

const SCENE: &str = r#"<X3D version="4.0"><Scene>
  <Viewpoint position="0 3 9" orientation="1 0 0 -0.3"/>
  <NavigationInfo headlight="false"/>
  <DirectionalLight direction="-0.3 -1 -0.4" shadows="true" global="true"/>
  <Shape><Appearance><Material diffuseColor="0.6 0.6 0.6"/></Appearance>
    <IndexedFaceSet solid="false" coordIndex="0 1 2 3 -1"><Coordinate point="-6 0 -6 -6 0 6 6 0 6 6 0 -6"/></IndexedFaceSet></Shape>
  <Transform translation="0 1 0"><Shape><Appearance><Material diffuseColor="0.8 0.3 0.2"/></Appearance><Box size="1.5 2 1.5"/></Shape></Transform>
</Scene></X3D>"#;

#[test]
fn shadows_change_the_picture_and_a_no_op_does_not() {
    let Some(gpu) = gpu() else { return };
    let scene = x3d_scene::parse_str(SCENE).unwrap();
    let base = Shot { size: (160, 120), msaa: 1, ..Shot::default() };
    let mut report = AbReport::new(&gpu, base.size, 6, 2);
    for f in [abtest::preset("shadows", &base).unwrap(), abtest::custom(&base, "exposure=1", "exposure=1").unwrap()] {
        report.cases.push(abtest::run_case(&gpu, &scene, "box", &f, 6, 2, true).unwrap());
    }
    let (shadows, noop) = (&report.cases[0], &report.cases[1]);
    for c in &report.cases {
        assert_eq!((c.a.frame_ms.len(), c.b.frame_ms.len()), (6, 6), "every frame of both sides is timed");
        assert_eq!((c.a.set_scene_ms.len(), c.a.first_frame_ms.len()), (2, 2), "a fresh renderer each round");
        assert!(c.frame().is_some());
    }
    assert!(shadows.look.as_ref().unwrap().diff.bad_pixels > 0, "a shadow falls on the floor");
    assert_eq!(noop.look.as_ref().unwrap().diff.bad_pixels, 0, "the same settings draw the same picture");

    let html = abtest::html(&report);
    assert!(html.starts_with("<!DOCTYPE html>") && html.contains("data:image/png;base64,"));
    assert_eq!(html.matches("<section id=case").count(), 2);
    let json = abtest::json(&report);
    assert_eq!(json["cases"][0]["samples"]["b"]["frame_ms"].as_array().unwrap().len(), 6);
    assert_eq!(json["cases"][0]["feature"], "shadows");
    let trace = abtest::trace(&report);
    let frames = trace["traceEvents"].as_array().unwrap().iter().filter(|e| e["name"] == "frame").count();
    assert_eq!(frames, 2 * 2 * 6, "one slice per frame, per side, per case");
}

/// Runs last under `--test-threads=1` (libtest sorts by name): no wgpu validation error escaped an
/// error scope in this binary. wgpu only logs those, and a rejected command draws nothing.
#[test]
fn zz_wgpu_validation_stayed_clean() {
    let n = x3d_render::gpu::uncaptured_errors();
    assert!(
        n == 0,
        "{n} uncaptured wgpu validation error(s): {}",
        x3d_render::gpu::last_uncaptured_errors().join(" | ")
    );
}
