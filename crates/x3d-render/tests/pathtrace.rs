//! Truth mode: the path tracer agrees with the rasterizer where the rasterizer is exact, and
//! differs where it approximates.
//!
//! Witnesses:
//!   1. A lone PhysicalMaterial sphere under a directional light (no shadows or bounces possible):
//!      the path-traced image matches the rasterized one.
//!   2. Add a box over the floor: the path tracer puts its shadow on the floor, the rasterizer (shadows
//!      off) does not. Control: without the box the two agree on the floor.
//!   3. More samples, less noise: 64 samples per pixel sit closer to a 512-sample reference than 8 do.
//!   4. Textures land where the rasterizer puts them (an asymmetric PixelTexture, unlit).
//!   5. Classic Material follows X3D's own equation: it matches the rasterizer's linear colour mode.
//!   6. A half-transparent plane lets half the light through. (The rasterizer blends display values, so it
//!      draws half of white as 127, not the 188 that half the light is.)
//!   7. Sky and ground gradients match the rasterizer's Background.
//!   8. Many point lights (sampled through the light grid) light a floor as the rasterizer's loop does.
//!   9. An OrthoViewpoint traces parallel rays.
//!  10. A ClipPlane cuts the traced sphere where it cuts the rasterized one.
//!  11. A GeneratedCubeMapTexture sphere is a mirror: it shows the Background around it.
//!  12. The denoiser brings 16 samples per pixel closer to the converged picture.
//!  13. Fog fades what the camera sees toward the fog colour by distance, as the rasterizer's does.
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
    raster_with(gpu, xml, RenderSettings::default())
}

fn raster_with(gpu: &Gpu, xml: &str, settings: RenderSettings) -> RgbaImage {
    let mut scene = x3d_scene::parse_str(xml).unwrap();
    scene.advance(0.0);
    render_scene(gpu, &scene, &Shot { size: SIZE, msaa: 4, settings, viewpoint: None }).unwrap()
}

fn truth(gpu: &Gpu, xml: &str, spp: u32) -> RgbaImage {
    truth_with(gpu, xml, spp, false)
}

fn truth_with(gpu: &Gpu, xml: &str, spp: u32, denoise: bool) -> RgbaImage {
    let mut scene = x3d_scene::parse_str(xml).unwrap();
    scene.advance(0.0);
    let camera = camera_for(&scene, None);
    let o = x3d_render::pathtrace::TruthOptions { spp, headlight: scene.headlight, denoise, ..Default::default() };
    x3d_render::pathtrace::render(gpu, &scene, &camera, SIZE, &o).unwrap()
}

fn mean_luma(a: &RgbaImage, keep: impl Fn(u32, u32) -> bool) -> f64 {
    let (mut sum, mut n) = (0.0f64, 0.0f64);
    for (x, y, p) in a.enumerate_pixels() {
        if keep(x, y) {
            sum += luma(p);
            n += 1.0;
        }
    }
    sum / n.max(1.0)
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

#[test]
fn textures_land_where_the_rasterizer_puts_them() {
    let Some(gpu) = gpu() else { return };
    // Four colours in a 2×2 PixelTexture (rows from the bottom, as X3D lists them), on an unlit quad.
    let xml = r#"<X3D><Scene>
      <Viewpoint position="0 0 3"/>
      <NavigationInfo headlight="false"/>
      <Shape><Appearance><PixelTexture image="2 2 3 0xFF0000 0x00FF00 0x0000FF 0xFFFFFF"/></Appearance>
        <IndexedFaceSet coordIndex="0 1 2 3 -1"><Coordinate point="-1 -1 0 1 -1 0 1 1 0 -1 1 0"/>
        <TextureCoordinate point="0 0 1 0 1 1 0 1"/></IndexedFaceSet></Shape>
    </Scene></X3D>"#;
    let (r, t) = (raster(&gpu, xml), truth(&gpu, xml, 8));
    let d = mean_abs(&r, &t);
    let px = |img: &RgbaImage, x: f32, y: f32| *img.get_pixel((x * SIZE.0 as f32) as u32, (y * SIZE.1 as f32) as u32);
    eprintln!(
        "PixelTexture quad: mean |Δ| {d:.2}; bottom left raster {:?} truth {:?}",
        px(&r, 0.4, 0.6),
        px(&t, 0.4, 0.6)
    );
    assert!(d < 3.0, "mean |Δ| {d}");
    assert!(px(&t, 0.42, 0.58)[0] > 200 && px(&t, 0.42, 0.58)[1] < 60, "red at the bottom left");
}

#[test]
fn classic_materials_match_the_linear_colour_mode() {
    let Some(gpu) = gpu() else { return };
    let xml = r#"<X3D><Scene>
      <Viewpoint position="0 0 6"/>
      <NavigationInfo headlight="false"/>
      <DirectionalLight direction="-0.4 -0.5 -1" intensity="0.9"/>
      <Shape><Appearance><Material diffuseColor="0.2 0.6 0.9" specularColor="0.5 0.5 0.5" shininess="0.3"/></Appearance><Sphere radius="1.5"/></Shape>
    </Scene></X3D>"#;
    let settings = RenderSettings { color_mode: x3d_render::ColorMode::Linear, ..Default::default() };
    let (r, t) = (raster_with(&gpu, xml, settings), truth(&gpu, xml, 32));
    let d = mean_abs(&r, &t);
    eprintln!("classic sphere: mean |Δ| {d:.2}");
    assert!(d < 2.5, "mean |Δ| {d}");
}

#[test]
fn half_transparent_surfaces_let_half_the_light_through() {
    let Some(gpu) = gpu() else { return };
    let xml = r#"<X3D><Scene>
      <Viewpoint position="0 0 4"/>
      <NavigationInfo headlight="false"/>
      <Background skyColor="1 1 1"/>
      <Shape><Appearance><UnlitMaterial emissiveColor="0 0 0" transparency="0.5"/></Appearance><Box size="1.5 1.5 0.01"/></Shape>
    </Scene></X3D>"#;
    let t = truth(&gpu, xml, 64);
    let r = raster(&gpu, xml);
    let centre = |x: u32, y: u32| (x as i32 - 80).abs() < 15 && (y as i32 - 60).abs() < 15;
    let (lt, lr) = (mean_luma(&t, centre), mean_luma(&r, centre));
    eprintln!("half-transparent black over white: truth {lt:.1}, raster {lr:.1}");
    // Half of white's light comes through (linear 0.5 → sRGB 188); the rasterizer halves the display value.
    assert!((lt - 188.0).abs() < 6.0, "truth {lt}");
    assert!((lr - 127.0).abs() < 6.0, "raster {lr}");
}

#[test]
fn sky_and_ground_gradients_match_the_background() {
    let Some(gpu) = gpu() else { return };
    let xml = r#"<X3D><Scene>
      <Viewpoint position="0 0 0" fieldOfView="1.2"/>
      <Background skyColor="0.1 0.2 0.6 0.4 0.6 0.9 0.9 0.8 0.6" skyAngle="0.8 1.5"
                  groundColor="0.1 0.1 0.05 0.4 0.35 0.2" groundAngle="1.4"/>
    </Scene></X3D>"#;
    let (r, t) = (raster(&gpu, xml), truth(&gpu, xml, 4));
    let d = mean_abs(&r, &t);
    eprintln!("gradient sky: mean |Δ| {d:.2}");
    assert!(d < 3.0, "mean |Δ| {d}");
}

#[test]
fn many_point_lights_light_a_floor_as_the_rasterizer_does() {
    let Some(gpu) = gpu() else { return };
    let mut lights = String::new();
    for i in 0..64 {
        let (x, z) = ((i % 8) as f32 - 3.5, (i / 8) as f32 - 3.5);
        let c = [0, 1, 2].map(|k| u8::from(i % 3 == k));
        lights += &format!(
            r#"<PointLight location="{x} 0.4 {z}" radius="1.5" intensity="0.6" color="{} {} {}" attenuation="0 0 1"/>"#,
            c[0], c[1], c[2]
        );
    }
    let xml = format!(
        r#"<X3D><Scene>
      <Viewpoint position="0 9 0.01" orientation="1 0 0 -1.5707"/>
      <NavigationInfo headlight="false"/>
      {lights}
      <Shape><Appearance><PhysicalMaterial baseColor="0.8 0.8 0.8" metallic="0" roughness="0.9"/></Appearance>
        <IndexedFaceSet coordIndex="0 1 2 3 -1" solid="false"><Coordinate point="-5 0 5 5 0 5 5 0 -5 -5 0 -5"/></IndexedFaceSet></Shape>
    </Scene></X3D>"#
    );
    let (r, t) = (raster(&gpu, &xml), truth(&gpu, &xml, 256));
    let all = |_: u32, _: u32| true;
    let (lr, lt) = (mean_luma(&r, all), mean_luma(&t, all));
    eprintln!("64 point lights on a floor: mean luma raster {lr:.1}, truth {lt:.1}, mean |Δ| {:.2}", mean_abs(&r, &t));
    assert!(lr > 20.0, "the floor is lit: {lr}");
    assert!((lr - lt).abs() < 0.06 * lr, "raster {lr}, truth {lt}");
}

#[test]
fn ortho_viewpoints_trace_parallel_rays() {
    let Some(gpu) = gpu() else { return };
    let xml = SPHERE
        .replace(r#"<Viewpoint position="0 0 6"/>"#, r#"<OrthoViewpoint position="0 0 6" fieldOfView="-2 -2 2 2"/>"#);
    let (r, t) = (raster(&gpu, &xml), truth(&gpu, &xml, 32));
    let d = mean_abs(&r, &t);
    eprintln!("ortho sphere: mean |Δ| {d:.2}");
    assert!(d < 2.5, "mean |Δ| {d}");
}

#[test]
fn clip_planes_cut_the_traced_sphere_where_they_cut_the_rasterized_one() {
    let Some(gpu) = gpu() else { return };
    let xml = r#"<X3D><Scene>
      <Viewpoint position="0 0 6"/>
      <Group><ClipPlane plane="1 0 0 0"/>
        <Shape><Appearance><UnlitMaterial emissiveColor="1 1 1"/></Appearance><Sphere radius="1.5"/></Shape></Group>
    </Scene></X3D>"#;
    let (r, t) = (raster(&gpu, xml), truth(&gpu, xml, 8));
    let lit = |img: &RgbaImage, left: bool| {
        img.enumerate_pixels().filter(|(x, _, p)| (*x < SIZE.0 / 2) == left && luma(p) > 128.0).count()
    };
    eprintln!(
        "clipped sphere: raster left {} right {}, truth left {} right {}",
        lit(&r, true),
        lit(&r, false),
        lit(&t, true),
        lit(&t, false)
    );
    assert!(lit(&t, true) < 20, "the left half is cut away");
    assert!(lit(&t, false) > 1500);
    assert!((lit(&t, false) as f64 - lit(&r, false) as f64).abs() < 0.05 * lit(&r, false) as f64);
}

#[test]
fn a_generated_cube_map_sphere_is_a_mirror_of_the_background() {
    let Some(gpu) = gpu() else { return };
    let xml = r#"<X3D><Scene>
      <Viewpoint position="0 0 6"/>
      <NavigationInfo headlight="false"/>
      <Background skyColor="0.2 0.4 0.9" groundColor="0.5 0.3 0.1"/>
      <Shape><Appearance><Material diffuseColor="1 1 1"/><GeneratedCubeMapTexture/></Appearance><Sphere radius="1.5"/></Shape>
    </Scene></X3D>"#;
    let t = truth(&gpu, xml, 16);
    // The top of the sphere mirrors the blue sky, the bottom the brown ground.
    let top = *t.get_pixel(80, 40);
    let bottom = *t.get_pixel(80, 85);
    eprintln!("mirror sphere: top {top:?}, bottom {bottom:?}");
    assert!(top[2] > top[0] + 60, "sky blue on top: {top:?}");
    assert!(bottom[0] > bottom[2] + 40, "ground brown below: {bottom:?}");
}

#[test]
fn the_denoiser_brings_a_few_samples_closer_to_the_converged_picture() {
    let Some(gpu) = gpu() else { return };
    let xml = floor_scene(true);
    let reference = truth(&gpu, &xml, 512);
    let raw = rmse(&truth(&gpu, &xml, 16), &reference);
    let denoised = rmse(&truth_with(&gpu, &xml, 16, true), &reference);
    eprintln!("RMSE vs 512 spp at 16 spp: raw {raw:.2}, denoised {denoised:.2}");
    assert!(denoised < 0.8 * raw, "raw {raw}, denoised {denoised}");
}

#[test]
fn fog_fades_surfaces_as_the_rasterizer_does() {
    let Some(gpu) = gpu() else { return };
    for kind in ["LINEAR", "EXPONENTIAL"] {
        let xml = format!(
            r#"<X3D><Scene>
          <Viewpoint position="0 0 6"/>
          <NavigationInfo headlight="false"/>
          <Fog color="0.9 0.9 0.9" fogType="{kind}" visibilityRange="12"/>
          <Transform translation="-1.2 0 0"><Shape><Appearance><UnlitMaterial emissiveColor="0.1 0.3 0.6"/></Appearance><Box size="1.5 1.5 1.5"/></Shape></Transform>
          <Transform translation="1.2 0 -4"><Shape><Appearance><UnlitMaterial emissiveColor="0.6 0.2 0.1"/></Appearance><Box size="1.5 1.5 1.5"/></Shape></Transform>
        </Scene></X3D>"#
        );
        let (r, t) = (raster(&gpu, &xml), truth(&gpu, &xml, 8));
        let d = mean_abs(&r, &t);
        eprintln!("{kind} fog: mean |Δ| {d:.2}");
        assert!(d < 3.0, "{kind}: mean |Δ| {d}");
    }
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
