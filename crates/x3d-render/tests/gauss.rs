//! GaussianSplats as 3D Gaussian splats (S6 rung D0), checked from the picture alone:
//!   1. orientation: one long splat turned 30° about the view axis is drawn along 30°, measured from the
//!      image's second moments; written w x y z instead of x y z w (control) it is not;
//!   2. depth order: a near red splat in front of a far blue one shows red at the overlap in either file
//!      order; drawn unsorted (control) one of the orders shows blue;
//!   3. the footprint: a round splat of scale s at distance d covers 3 sigma either side, sigma = f s / d
//!      (with the 0.3 px² low-pass), within a pixel.
//!
//! The cross-engine witness (X_ITE 16.6.0 and Babylon.js 9.32.0 on the same clouds) lives with the S6 demos.
#![allow(clippy::unwrap_used)]

use x3d_render::headless::{Shot, render_scene};
use x3d_render::{Gpu, RenderSettings};

fn gpu() -> Option<Gpu> {
    match Gpu::headless(x3d_render::Backend::Auto) {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            assert!(std::env::var("CI").is_err(), "CI must have a GPU (lavapipe): {e}");
            eprintln!("skipping: {e}");
            None
        }
    }
}

const N: u32 = 256;

fn scene(splats: &str) -> x3d_scene::Scene {
    x3d_scene::parse_str(&format!(
        "<X3D version='4.1'><Scene><NavigationInfo headlight='false'/><Background skyColor='0 0 0'/>\
         <Viewpoint position='0 0 5' fieldOfView='0.6'/>{splats}</Scene></X3D>"
    ))
    .unwrap()
}

fn shot(gpu: &Gpu, s: &x3d_scene::Scene, unsorted: bool) -> image::RgbaImage {
    let settings = RenderSettings { unsorted_splats: unsorted, ..Default::default() };
    render_scene(gpu, s, &Shot { size: (N, N), msaa: 1, settings, viewpoint: None }).unwrap()
}

/// Angle (degrees, image y up) of the principal axis of the drawn brightness.
fn principal_angle(img: &image::RgbaImage) -> f64 {
    let (mut m, mut mx, mut my) = (0.0, 0.0, 0.0);
    let w = |p: &image::Rgba<u8>| f64::from(p.0[0].max(p.0[1]).max(p.0[2]));
    for (x, y, p) in img.enumerate_pixels() {
        let v = w(p);
        m += v;
        mx += v * f64::from(x);
        my += v * f64::from(y);
    }
    let (cx, cy) = (mx / m, my / m);
    let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
    for (x, y, p) in img.enumerate_pixels() {
        let (dx, dy, v) = (f64::from(x) - cx, cy - f64::from(y), w(p));
        xx += v * dx * dx;
        yy += v * dy * dy;
        xy += v * dx * dy;
    }
    0.5 * (2.0 * xy).atan2(xx - yy).to_degrees()
}

#[test]
fn a_long_splat_is_drawn_along_its_quaternion() {
    let Some(gpu) = gpu() else { return };
    let (s, c) = (15f64.to_radians().sin(), 15f64.to_radians().cos()); // 30° about z
    let splat = |q: String| {
        scene(&format!(
            "<GaussianSplats positions='0 0 0' scales='0.6 0.06 0.06' opacities='1' orientations='{q}' \
             sphericalHarmonicsDegree0Coef0='1.7725 1.7725 1.7725'/>"
        ))
    };
    let right = principal_angle(&shot(&gpu, &splat(format!("0 0 {s} {c}")), false));
    let wxyz = principal_angle(&shot(&gpu, &splat(format!("{c} 0 0 {s}")), false));
    eprintln!("30° about z: drawn at {right:.2}°; written w x y z: {wxyz:.2}°");
    assert!((right - 30.0).abs() < 1.0, "{right}");
    assert!((wxyz - 30.0).abs() > 10.0, "the control must not land on 30°: {wxyz}");
}

#[test]
fn the_near_splat_covers_the_far_one_in_either_file_order_and_not_when_unsorted() {
    let Some(gpu) = gpu() else { return };
    let red = "<GaussianSplats positions='0 0 1' scales='.4 .4 .4' opacities='.95' sphericalHarmonicsDegree0Coef0='1.7725 -1.7725 -1.7725'/>";
    let blue = "<GaussianSplats positions='0.05 0 0' scales='.4 .4 .4' opacities='.95' sphericalHarmonicsDegree0Coef0='-1.7725 -1.7725 1.7725'/>";
    // one cloud holding both splats, in two orders: the per-splat sort decides
    let both = |first_near: bool| {
        let (a, b) = if first_near {
            ("0 0 1 0.05 0 0", "1.7725 -1.7725 -1.7725 -1.7725 -1.7725 1.7725")
        } else {
            ("0.05 0 0 0 0 1", "-1.7725 -1.7725 1.7725 1.7725 -1.7725 -1.7725")
        };
        scene(&format!(
            "<GaussianSplats positions='{a}' scales='.4 .4 .4 .4 .4 .4' opacities='.95 .95' sphericalHarmonicsDegree0Coef0='{b}'/>"
        ))
    };
    let mid = |img: image::RgbaImage| img.get_pixel(N / 2, N / 2).0;
    let mut seen = Vec::new();
    for first_near in [true, false] {
        let p = mid(shot(&gpu, &both(first_near), false));
        seen.push(p);
        assert!(p[0] > 200 && p[2] < 60, "near red in front (near first in file: {first_near}): {p:?}");
    }
    // two clouds, far one first in the file: the cloud sort decides
    let p = mid(shot(&gpu, &scene(&format!("{blue}{red}")), false));
    assert!(p[0] > 200 && p[2] < 60, "clouds sorted too: {p:?}");
    let unsorted: Vec<[u8; 4]> = [true, false].iter().map(|&f| mid(shot(&gpu, &both(f), true))).collect();
    eprintln!("sorted centres {seen:?}; unsorted {unsorted:?}");
    assert!(unsorted.iter().any(|p| p[2] > 200), "unsorted, one order shows the far blue splat: {unsorted:?}");
}

#[test]
fn a_round_splat_covers_what_its_gaussian_says() {
    let Some(gpu) = gpu() else { return };
    let img = shot(
        &gpu,
        &scene(
            "<GaussianSplats positions='0 0 0' scales='.2 .2 .2' opacities='1' sphericalHarmonicsDegree0Coef0='1.7725 1.7725 1.7725'/>",
        ),
        false,
    );
    // sigma in pixels: f s / d, f = (N/2) / tan(fov/2); plus the 0.3 px² low-pass of the projection
    let f = f64::from(N) / 2.0 / (0.3f64).tan();
    let sigma = ((f * 0.2 / 5.0).powi(2) + 0.3).sqrt();
    // drawn out to whichever comes first: alpha 1/255 (r = sigma sqrt(2 ln(0.99 * 255)) = 3.33 sigma) or
    // the edge of the 3-sigma quad (as 3DGS and X_ITE draw it): so 3 sigma either side
    let drawn = (0..N).filter(|&x| img.get_pixel(x, N / 2).0[0] > 0).count() as f64;
    let expect = 2.0 * sigma * (3.0f64).min((2.0 * (0.99f64 * 255.0).ln()).sqrt());
    eprintln!("sigma {sigma:.2} px: drawn width {drawn} px, expected {expect:.1} px");
    assert!((drawn - expect).abs() <= 2.0, "{drawn} vs {expect}");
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
