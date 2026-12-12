//! Spatial Glass on the GPU against an exact rounded box on the CPU, every pixel.
//! Each check has a control that must fail.
#![allow(clippy::unwrap_used)]

use glam::{Vec3, Vec4};
use x3d_render::headless::{Offscreen, camera_for};
use x3d_render::{Gpu, RenderSettings, Renderer, ToneMap};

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

const W: u32 = 320;
const H: u32 = 240;
const PW: f32 = 600.0; // panel, mm
const PH: f32 = 400.0;
const R: f32 = 60.0;

fn sd(px: f32, py: f32) -> f32 {
    let (qx, qy) = (px.abs() - PW / 2.0 + R, py.abs() - PH / 2.0 + R);
    (qx.max(0.0).hypot(qy.max(0.0))) + qx.max(qy).min(0.0) - R
}

/// One solid red panel 0.6 × 0.4 m at the origin, facing +z; optionally a grey box between it and the camera.
fn shot(msaa: u32, occluder: bool) -> Option<(image::RgbaImage, glam::Mat4, Vec3)> {
    let g = gpu()?;
    let box_ = if occluder {
        "<Transform translation='0.15 0 0.4'><Shape><Appearance><Material diffuseColor='0.5 0.5 0.5'/></Appearance><Box size='0.12 0.6 0.05'/></Shape></Transform>"
    } else {
        ""
    };
    let xml = format!(
        "<X3D version='4.0'><Scene><NavigationInfo headlight='true'/><Background skyColor='0.05 0.05 0.05'/><Viewpoint position='0 0 1.6' fieldOfView='0.8'/>{box_}</Scene></X3D>"
    );
    let scene = x3d_scene::parse_str(&xml).unwrap();
    let mut r = Renderer::new(&g, wgpu::TextureFormat::Rgba8Unorm, msaa);
    r.set_scene(&scene);
    let cam = camera_for(&scene, None);
    let mut inst = vec![0.0f32; 28];
    inst[4..7].copy_from_slice(&[PW / 1000.0, 0.0, 0.0]); // right × width
    inst[8..11].copy_from_slice(&[0.0, PH / 1000.0, 0.0]); // up × height
    inst[12..16].copy_from_slice(&[PW, PH, R, 0.0]);
    inst[16..20].copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
    inst[20..24].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]); // solid, no glow, no rim
    {
        let (gl, d, q) = r.glass_mut();
        gl.set_panels(d, q, &inst);
    }
    let target = Offscreen::new(&g.device, (W, H), r.color_format());
    let settings = RenderSettings { tone_map: ToneMap::Aces, bloom: 0.0, ..RenderSettings::default() };
    r.render(&target.view, (W, H), &cam, &settings);
    let img = target.read(&g).unwrap();
    let vp = cam.projection(W as f32 / H as f32) * cam.view();
    Some((img, vp, cam.eye()))
}

/// Pixels where the GPU says "panel" and the exact shape disagrees, away from a 1.5 px anti-aliased rim.
fn mismatches(img: &image::RgbaImage, vp: glam::Mat4, eye: Vec3, shift_mm: f32, box_hides: bool) -> (u32, u32) {
    let inv = vp.inverse();
    let (mut bad, mut inside) = (0, 0);
    for y in 0..H {
        for x in 0..W {
            let ndc =
                Vec4::new((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0, 1.0, 1.0);
            let far = inv * ndc;
            let d = (far.truncate() / far.w - eye).normalize();
            let t = -eye.z / d.z;
            let hit = eye + d * t;
            let (px, py) = (hit.x * 1000.0 - shift_mm, hit.y * 1000.0);
            let s = sd(px, py);
            let mm_per_px = (t * 2.0 * (0.4f32).tan() / H as f32) * 1000.0;
            if s.abs() < 1.5 * mm_per_px {
                continue;
            }
            // the box (centre x 0.15 m, half 0.06 × 0.3, 0.4 m in front) seen from the eye on the axis: scale the hit by 1.2/1.6
            let (bx, by) = (hit.x * 0.75, hit.y * 0.75);
            let hidden = box_hides && (bx - 0.15).abs() < 0.06 && by.abs() < 0.3;
            let near_edge =
                ((bx - 0.15).abs() - 0.06).abs() < 0.004 + 2.0 * mm_per_px / 1000.0 || (by.abs() - 0.3).abs() < 0.012;
            if box_hides && near_edge && (bx - 0.15).abs() < 0.08 {
                continue; // the box's own silhouette, which its depth blurs by a few mm
            }
            let want = s < 0.0 && !hidden;
            let p = img.get_pixel(x, y).0;
            let red = i32::from(p[0]) - i32::from(p[1]) > 60;
            inside += u32::from(want);
            bad += u32::from(red != want);
        }
    }
    (bad, inside)
}

#[test]
fn a_panel_covers_exactly_its_rounded_box() {
    let Some((img, vp, eye)) = shot(1, false) else { return };
    let (bad, inside) = mismatches(&img, vp, eye, 0.0, false);
    let (ctl, _) = mismatches(&img, vp, eye, 20.0, false);
    eprintln!("panel: {bad} pixels disagree of {inside} inside; control shifted 20 mm: {ctl}");
    assert!(inside > 5000, "the panel must fill a good part of the frame: {inside}");
    assert_eq!(bad, 0, "GPU and exact shape disagree on {bad} pixels");
    assert!(ctl > 100, "the control (shape 20 mm off) must disagree: {ctl}");
}

#[test]
fn with_msaa_too_and_a_box_in_front_stays_in_front() {
    let Some((img, vp, eye)) = shot(4, true) else { return };
    let (bad, inside) = mismatches(&img, vp, eye, 0.0, true);
    let (ctl, _) = mismatches(&img, vp, eye, 0.0, false);
    eprintln!("msaa 4 with occluder: {bad} disagree of {inside}; control ignoring the box: {ctl}");
    assert_eq!(bad, 0, "{bad} pixels disagree");
    assert!(ctl > 100, "the control (glass drawn over the box) must disagree: {ctl}");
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
