//! Clustered lighting: lights past the 16 in the frame uniform still light the scene, and light it
//! exactly as the uniform path would.
//!
//! Witnesses:
//!   1. On a floor under an 8 × 8 grid of small point lights (64, headlight off), the pool of light
//!      under every one of them is lit; without clusters only the first 16 were.
//!   2. The 64-light picture matches, pixel for pixel within rounding, the sum of four pictures of
//!      16 lights each (all on the uniform path). The pools do not overlap, so the sum is exact.
#![allow(clippy::unwrap_used)]

use image::RgbaImage;
use x3d_render::{Gpu, RenderSettings, Shot, render_scene};

fn gpu() -> Option<Gpu> {
    match Gpu::headless(x3d_render::Backend::Auto) {
        Ok(g) => Some(g),
        Err(e) => {
            assert!(std::env::var("CI").is_err(), "CI must have a GPU (lavapipe): {e}");
            eprintln!("skipping: {e}");
            None
        }
    }
}

const N: usize = 8;
const CLASSIC: &str = r#"<Material diffuseColor="0.9 0.9 0.9"/>"#;
const PHYSICAL: &str = r#"<PhysicalMaterial baseColor="0.9 0.9 0.9" metallic="0" roughness="0.6"/>"#;
const SPACING: f32 = 2.5;

fn light_pos(k: usize) -> (f32, f32) {
    let half = (N as f32 - 1.0) * SPACING / 2.0;
    ((k % N) as f32 * SPACING - half, (k / N) as f32 * SPACING - half)
}

/// The floor lit by the lights whose index is in `which`.
fn scene(which: impl Iterator<Item = usize>, material: &str) -> String {
    let mut s = String::from(
        r#"<X3D><Scene>
  <Viewpoint position="0 30 0" orientation="1 0 0 -1.5708"/>
  <NavigationInfo headlight="false"/>
  <Shape><Appearance>MATERIAL</Appearance><Box size="24 0.1 24"/></Shape>
"#,
    )
    .replace("MATERIAL", material);
    for k in which {
        let (x, z) = light_pos(k);
        let c = [[1.0, 0.4, 0.2], [0.2, 1.0, 0.4], [0.3, 0.5, 1.0]][k % 3];
        s.push_str(&format!(
            "  <PointLight global=\"true\" location=\"{x} 0.35 {z}\" radius=\"1.1\" intensity=\"0.9\" color=\"{} {} {}\"/>\n",
            c[0], c[1], c[2]
        ));
    }
    s.push_str("</Scene></X3D>");
    s
}

fn render(gpu: &Gpu, xml: &str) -> RgbaImage {
    let scene = x3d_scene::parse_str(xml).unwrap();
    let shot = Shot { size: (320, 320), msaa: 1, settings: RenderSettings::default(), viewpoint: None };
    render_scene(gpu, &scene, &shot).unwrap()
}

/// Where light `k` lands on screen (top-down view of a 24 × 24 floor seen from 30 up, 45° fov).
fn pixel_of(k: usize, size: u32) -> (u32, u32) {
    let (x, z) = light_pos(k);
    let half = 30.0 * (std::f32::consts::FRAC_PI_8).tan();
    let px = ((x / half) * 0.5 + 0.5) * size as f32;
    let py = ((z / half) * 0.5 + 0.5) * size as f32;
    (px as u32, py as u32)
}

fn brightness(img: &RgbaImage, (x, y): (u32, u32)) -> u32 {
    let p = img.get_pixel(x, y);
    u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])
}

#[test]
fn every_one_of_64_lights_is_drawn() {
    let Some(gpu) = gpu() else { return };
    let img = render(&gpu, &scene(0..N * N, CLASSIC));
    let dark: Vec<usize> = (0..N * N).filter(|&k| brightness(&img, pixel_of(k, 320)) < 150).collect();
    // Between the pools the floor stays dark (no light leaks into froxels it does not reach).
    let between = brightness(&img, (160, 160));
    eprintln!("unlit pools: {dark:?}; floor between pools: {between}");
    assert!(dark.is_empty(), "pools without light: {dark:?}");
    assert!(between < 10, "floor between pools {between}");
}

#[test]
fn a_directional_light_after_64_point_lights_still_lights_the_floor() {
    let Some(gpu) = gpu() else { return };
    // The 64-light floor, plus a red sun written last. Only global point and spot lights fit the
    // clusters, so the sun must get one of the 16 uniform places, ahead of point lights that can go
    // elsewhere. (In scene order it was light 65 and was dropped: the floor between pools stayed black.)
    let xml = scene(0..N * N, CLASSIC)
        .replace("</Scene>", "  <DirectionalLight direction='0 -1 0' color='1 0 0' intensity='0.8'/>\n</Scene>");
    let img = render(&gpu, &xml);
    let between = img.get_pixel(160, 160).0;
    eprintln!("floor between pools: {between:?}");
    assert!(between[0] > 100 && between[1] < 40 && between[2] < 40, "the red sun lights the floor: {between:?}");
    // And the point lights still all land (now through the clusters).
    let dark: Vec<usize> = (0..N * N).filter(|&k| brightness(&img, pixel_of(k, 320)) < 150).collect();
    assert!(dark.is_empty(), "pools without light: {dark:?}");
}

#[test]
fn clustered_lights_match_the_uniform_path() {
    let Some(gpu) = gpu() else { return };
    for (name, material) in [("classic", CLASSIC), ("physical", PHYSICAL)] {
        let all = render(&gpu, &scene(0..N * N, material));
        let parts: Vec<RgbaImage> = (0..4).map(|q| render(&gpu, &scene(q * 16..(q + 1) * 16, material))).collect();
        let mut worst = 0i32;
        let mut sq = 0.0f64;
        for (i, p) in all.pixels().enumerate() {
            let (x, y) = ((i as u32) % all.width(), (i as u32) / all.width());
            for c in 0..3 {
                let sum: i32 = parts.iter().map(|img| i32::from(img.get_pixel(x, y)[c])).sum::<i32>().min(255);
                let d = (i32::from(p[c]) - sum).abs();
                worst = worst.max(d);
                sq += f64::from(d * d);
            }
        }
        let rmse = (sq / f64::from(all.width() * all.height() * 3)).sqrt();
        let lit = all.pixels().filter(|p| p[0] > 20 || p[1] > 20 || p[2] > 20).count();
        eprintln!("{name}: 64 lights vs 4 × 16: RMSE {rmse:.3}, worst {worst}, lit pixels {lit}");
        assert!(lit > 64 * 100, "{name}: only {lit} lit pixels");
        assert!(rmse < 0.5, "{name}: RMSE {rmse}");
        assert!(worst <= 3, "{name}: worst pixel off by {worst}");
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
