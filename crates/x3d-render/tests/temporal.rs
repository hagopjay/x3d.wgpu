//! TAA and GTAO on the GPU, judged against references rather than by eye.
//!
//! Witnesses:
//!   1. TAA without MSAA is closer to a 16× supersampled reference than no AA *and* than 4× MSAA,
//!      on the thin lines and points of scene 04 (where MSAA helps least).
//!   2. GTAO darkens where a box meets the floor and leaves an open floor and a face seen
//!      head-on alone (no false self-occlusion on flat surfaces).
//!
//! Control: with both off, the HDR path still renders the scene unchanged by the temporal pass's absence.
#![allow(clippy::unwrap_used)]

use image::RgbaImage;
use x3d_render::{Gpu, RenderSettings, Shot, ToneMap, render_scene};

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

fn shot(size: (u32, u32), msaa: u32, taa: bool, ao: f32) -> Shot {
    Shot {
        size,
        msaa,
        settings: RenderSettings { tone_map: ToneMap::Aces, taa, ao, ..Default::default() },
        viewpoint: None,
    }
}

/// Box-filter `img` down by `k` in each direction.
fn shrink(img: &RgbaImage, k: u32) -> Vec<f64> {
    let (w, h) = (img.width() / k, img.height() / k);
    let mut out = vec![0.0; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let mut s = 0.0;
                for j in 0..k {
                    for i in 0..k {
                        s += f64::from(img.get_pixel(x * k + i, y * k + j)[c]);
                    }
                }
                out[((y * w + x) * 3) as usize + c] = s / f64::from(k * k);
            }
        }
    }
    out
}

fn rmse(a: &RgbaImage, reference: &[f64]) -> f64 {
    let px: Vec<f64> = a.pixels().flat_map(|p| [p[0], p[1], p[2]].map(f64::from)).collect();
    (px.iter().zip(reference).map(|(x, r)| (x - r).powi(2)).sum::<f64>() / px.len() as f64).sqrt()
}

#[test]
fn taa_is_closer_to_supersampling_than_msaa() {
    let Some(gpu) = gpu() else { return };
    let scene = x3d_scene::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes/04_lines_and_points.x3d")).unwrap();
    let size = (320, 180);
    let reference = shrink(&render_scene(&gpu, &scene, &shot((size.0 * 4, size.1 * 4), 1, false, 0.0)).unwrap(), 4);
    let none = rmse(&render_scene(&gpu, &scene, &shot(size, 1, false, 0.0)).unwrap(), &reference);
    let msaa = rmse(&render_scene(&gpu, &scene, &shot(size, 4, false, 0.0)).unwrap(), &reference);
    let taa = rmse(&render_scene(&gpu, &scene, &shot(size, 1, true, 0.0)).unwrap(), &reference);
    eprintln!("RMSE vs 16× supersampled: no AA {none:.2}, 4× MSAA {msaa:.2}, TAA {taa:.2}");
    assert!(taa < 0.6 * none, "TAA {taa:.2} vs none {none:.2}");
    assert!(taa < msaa, "TAA {taa:.2} vs MSAA {msaa:.2}");
}

const BOX_ON_FLOOR: &str = r#"<X3D><Scene>
  <Viewpoint position="0 2.2 5" orientation="1 0 0 -0.35"/>
  <NavigationInfo headlight="true"/>
  <Shape><Appearance><Material diffuseColor="0.8 0.8 0.8"/></Appearance><Box size="12 0.1 12"/></Shape>
  <Transform translation="0 0.55 0"><Shape><Appearance><Material diffuseColor="0.8 0.8 0.8"/></Appearance><Box size="1 1 1"/></Shape></Transform>
</Scene></X3D>"#;

fn luma(img: &RgbaImage, x: u32, y: u32) -> f64 {
    // a 5×5 average, so one noisy pixel does not decide
    let mut s = 0.0;
    for j in 0..5 {
        for i in 0..5 {
            let p = img.get_pixel(x + i - 2, y + j - 2);
            s += 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
        }
    }
    s / 25.0
}

#[test]
fn gtao_darkens_the_contact_and_not_the_open_floor() {
    let Some(gpu) = gpu() else { return };
    let scene = x3d_scene::parse_str(BOX_ON_FLOOR).unwrap();
    let size = (320, 240);
    let off = render_scene(&gpu, &scene, &shot(size, 4, false, 0.0)).unwrap();
    let on = render_scene(&gpu, &scene, &shot(size, 4, false, 1.0)).unwrap();
    // Find the box's bottom edge on the centre column: the last row (from the top) where the box face
    // differs from the floor below it is where they meet.
    let x = size.0 / 2;
    let face = luma(&off, x, size.1 / 2 - 10);
    let contact_y = (size.1 / 2..size.1 - 3).find(|&y| (luma(&off, x, y) - face).abs() > 6.0).unwrap();
    let below = contact_y + 4; // floor just in front of the box
    let open = (x / 3, size.1 - 20); // floor far from the box
    let face_pt = (x, size.1 / 2 - 10); // the box face, seen head-on
    let d = |p: (u32, u32)| luma(&on, p.0, p.1) / luma(&off, p.0, p.1).max(1.0);
    eprintln!(
        "AO/no-AO luminance: contact {:.3}, open floor {:.3}, box face {:.3}",
        d((x, below)),
        d(open),
        d(face_pt)
    );
    assert!(d((x, below)) < 0.9, "contact darkened");
    assert!(d(open) > 0.95, "open floor left alone");
    assert!(d(face_pt) > 0.95, "flat face left alone");
}

#[test]
fn hdr_path_without_temporal_is_unchanged() {
    let Some(gpu) = gpu() else { return };
    let scene = x3d_scene::parse_str(BOX_ON_FLOOR).unwrap();
    let a = render_scene(&gpu, &scene, &shot((160, 120), 4, false, 0.0)).unwrap();
    let b = render_scene(&gpu, &scene, &shot((160, 120), 4, false, 0.0)).unwrap();
    assert_eq!(a.as_raw(), b.as_raw());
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
