//! Truth mode: the path tracer agrees with the rasterizer where the rasterizer is exact, and
//! differs where it approximates.
//!
//! Witnesses:
//!   1. A lone PhysicalMaterial sphere under a directional light (no shadows or bounces possible):
//!      the path-traced image matches the rasterized one.
//!   2. Add a box over the floor: the path tracer puts its shadow on the floor, the rasterizer (shadows
//!      off) does not. Control: without the box the two agree on the floor.
//!   3. More samples, less noise: 64 samples per pixel sit closer to a 512-sample reference than 8 do.
#![allow(clippy::unwrap_used)]

use image::RgbaImage;
use x3d_render::headless::camera_for;
use x3d_render::{Gpu, RenderSettings, Shot, render_scene};

fn gpu() -> Option<Gpu> {
    match Gpu::headless(x3d_render::Backend::Auto) {
        Ok(g) if g.budget.gpu_cull => Some(g),
        Ok(g) => {
            eprintln!("SKIPPED: no compute on {}", g.describe());
            None
        }
        Err(e) => {
            assert!(std::env::var("CI").is_err(), "CI must have a GPU (lavapipe): {e}");
            eprintln!("skipping: {e}");
            None
        }
    }
}

const SIZE: (u32, u32) = (160, 120);

fn raster(gpu: &Gpu, xml: &str) -> RgbaImage {
    let scene = x3d_scene::parse_str(xml).unwrap();
    render_scene(gpu, &scene, &Shot { size: SIZE, msaa: 4, settings: RenderSettings::default(), viewpoint: None })
        .unwrap()
}

fn truth(gpu: &Gpu, xml: &str, spp: u32) -> RgbaImage {
    let scene = x3d_scene::parse_str(xml).unwrap();
    let camera = camera_for(&scene, None);
    x3d_render::pathtrace::render(gpu, &scene, &camera, SIZE, spp, 1.0, scene.headlight).unwrap()
}

fn luma(p: &image::Rgba<u8>) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

fn mean_abs(a: &RgbaImage, b: &RgbaImage) -> f64 {
    a.pixels().zip(b.pixels()).map(|(p, q)| (luma(p) - luma(q)).abs()).sum::<f64>() / f64::from(a.width() * a.height())
}

fn rmse(a: &RgbaImage, b: &RgbaImage) -> f64 {
    (a.pixels().zip(b.pixels()).map(|(p, q)| (luma(p) - luma(q)).powi(2)).sum::<f64>()
        / f64::from(a.width() * a.height()))
    .sqrt()
}

const SPHERE: &str = r#"<X3D><Scene>
  <Viewpoint position="0 0 6"/>
  <NavigationInfo headlight="false"/>
  <DirectionalLight direction="-0.5 -0.6 -1" intensity="2" global="true"/>
  <Shape><Appearance><PhysicalMaterial baseColor="0.8 0.5 0.3" metallic="0" roughness="0.7"/></Appearance><Sphere radius="1.5"/></Shape>
</Scene></X3D>"#;

#[test]
fn a_lone_sphere_matches_the_rasterizer() {
    let Some(gpu) = gpu() else { return };
    let r = raster(&gpu, SPHERE);
    let t = truth(&gpu, SPHERE, 64);
    let lit = r.pixels().filter(|p| luma(p) > 20.0).count();
    let d = mean_abs(&r, &t);
    eprintln!("lone sphere: mean |Δluma| {d:.2} over {lit} lit pixels");
    assert!(lit > 2000, "the sphere is lit: {lit}");
    assert!(d < 2.5, "mean |Δ| {d}");
}

fn floor_scene(with_box: bool) -> String {
    let b = if with_box {
        r#"<Transform translation="0 1.2 0"><Shape><Appearance><PhysicalMaterial baseColor="0.7 0.7 0.7" metallic="0" roughness="0.8"/></Appearance><Box size="1.5 0.2 1.5"/></Shape></Transform>"#
    } else {
        ""
    };
    format!(
        r#"<X3D><Scene>
  <Viewpoint position="0 5 5" orientation="1 0 0 -0.7854"/>
  <NavigationInfo headlight="false"/>
  <DirectionalLight direction="-1 -1 0.3" intensity="1.5" global="true"/>
  <Shape><Appearance><PhysicalMaterial baseColor="0.6 0.6 0.6" metallic="0" roughness="0.9"/></Appearance><Box size="8 0.1 8"/></Shape>
  {b}
</Scene></X3D>"#
    )
}

#[test]
fn the_path_tracer_casts_shadows_the_rasterizer_without_shadow_maps_does_not() {
    let Some(gpu) = gpu() else { return };
    // Control: just the floor, nothing to shadow it.
    let (r0, t0) = (raster(&gpu, &floor_scene(false)), truth(&gpu, &floor_scene(false), 32));
    let control = mean_abs(&r0, &t0);
    // The light comes in at 45°, so the slab's shadow falls beside it: floor pixels the rasterizer
    // draws lit that the tracer leaves much darker.
    let (r1, t1) = (raster(&gpu, &floor_scene(true)), truth(&gpu, &floor_scene(true), 32));
    let darker = r1.pixels().zip(t1.pixels()).filter(|(p, q)| luma(q) < 0.6 * luma(p)).count();
    let darker0 = r0.pixels().zip(t0.pixels()).filter(|(p, q)| luma(q) < 0.6 * luma(p)).count();
    eprintln!("floor only: mean |Δ| {control:.2}, much darker px {darker0}; with box: much darker px {darker}");
    assert!(control < 2.5, "floor alone agrees: {control}");
    assert!(darker0 < 20, "no shadow without the box: {darker0}");
    assert!(darker > 100, "the box shades the floor in truth mode: {darker}");
}

#[test]
fn more_samples_mean_less_noise() {
    let Some(gpu) = gpu() else { return };
    let xml = floor_scene(true);
    let reference = truth(&gpu, &xml, 512);
    let e8 = rmse(&truth(&gpu, &xml, 8), &reference);
    let e64 = rmse(&truth(&gpu, &xml, 64), &reference);
    eprintln!("RMSE vs 512 spp: 8 spp {e8:.2}, 64 spp {e64:.2}");
    assert!(e64 < 0.6 * e8, "8 spp {e8}, 64 spp {e64}");
}
