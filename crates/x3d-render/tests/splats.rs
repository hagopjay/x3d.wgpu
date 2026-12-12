//! GaussianSplats: gravity on the GPU against the same sums in f64, and the picture.
#![allow(clippy::unwrap_used)]

use x3d_render::{Gpu, RenderSettings, Renderer};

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

const SOFT: f64 = 0.05;

/// A small rotating cloud of `n` bodies with zero total momentum, as X3D.
fn cloud(n: usize) -> String {
    let mut s = 1u32;
    let mut r = || {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        f64::from(s >> 8) / 16777216.0 - 0.5
    };
    let x: Vec<[f64; 3]> = (0..n).map(|_| [2.0 * r(), 2.0 * r(), 0.4 * r()]).collect();
    let mut v: Vec<[f64; 3]> = x.iter().map(|p| [-0.4 * p[1], 0.4 * p[0], 0.1 * r()]).collect();
    for k in 0..3 {
        let mean = v.iter().map(|q| q[k]).sum::<f64>() / n as f64;
        v.iter_mut().for_each(|q| q[k] -= mean);
    }
    let flat = |a: &[[f64; 3]]| a.iter().flatten().map(|f| format!("{f:.7}")).collect::<Vec<_>>().join(" ");
    format!(
        "<X3D version='4.1'><Scene><GaussianSplats positions='{}' scales='{}' opacities='{}'>\
         <MetadataFloat name='velocity' value='{}'/><MetadataFloat name='mass' value='{}'/>\
         <MetadataFloat name='softening' value='{SOFT}'/></GaussianSplats></Scene></X3D>",
        flat(&x),
        vec!["0.02 0.02 0.02"; n].join(" "),
        vec!["1"; n].join(" "),
        flat(&v),
        vec![format!("{:.9}", 1.0 / n as f64); n].join(" "),
    )
}

struct Sim {
    gpu: Gpu,
    renderer: Renderer,
    n: usize,
}

fn sim(n: usize) -> Option<Sim> {
    let gpu = gpu()?;
    let mut renderer = Renderer::new(&gpu, wgpu::TextureFormat::Rgba8Unorm, 1);
    if renderer.splats().is_none() {
        eprintln!("skipping: no compute");
        return None;
    }
    renderer.set_scene(&x3d_scene::parse_str(&cloud(n)).unwrap());
    Some(Sim { gpu, renderer, n })
}

impl Sim {
    fn step(&mut self, dt: f32, steps: u32) {
        let (s, device, queue) = self.renderer.splats_mut().unwrap();
        s.step(device, queue, dt, steps);
    }
    fn read(&mut self) -> Vec<f32> {
        let (s, device, queue) = self.renderer.splats_mut().unwrap();
        assert!(s.request(device, queue));
        self.gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let out = self.renderer.splats_mut().unwrap().0.poll().unwrap();
        assert_eq!(out.len(), self.n * 8);
        out
    }
    /// Energy, net momentum over gross momentum, in f64.
    fn totals(&mut self) -> (f64, f64) {
        let (n, d) = (self.n, self.read());
        let g = |i: usize| f64::from(d[i]);
        let (mut e, mut net, mut gross) = (0.0, [0.0; 3], 0.0);
        for i in 0..n {
            let m = g(4 * i + 3);
            let v: Vec<f64> = (0..3).map(|k| g(4 * (n + i) + k)).collect();
            let v2: f64 = v.iter().map(|q| q * q).sum();
            e += 0.5 * m * v2;
            gross += m * v2.sqrt();
            for k in 0..3 {
                net[k] += m * v[k];
            }
            for j in i + 1..n {
                let r2: f64 = (0..3).map(|k| (g(4 * i + k) - g(4 * j + k)).powi(2)).sum();
                e -= m * g(4 * j + 3) / (r2 + SOFT * SOFT).sqrt();
            }
        }
        (e, net.iter().map(|q: &f64| q * q).sum::<f64>().sqrt() / gross)
    }
}

#[test]
fn one_step_is_the_sum_over_all_pairs() {
    let Some(mut s) = sim(130) else { return };
    let (before, dt) = (s.read(), 1e-3f32);
    s.step(dt, 1);
    let after = s.read();
    let n = s.n;
    for i in 0..n {
        let mut a = [0.0f64; 3];
        for j in 0..n {
            let d: Vec<f64> = (0..3).map(|k| f64::from(before[4 * j + k] - before[4 * i + k])).collect();
            let r2: f64 = d.iter().map(|q| q * q).sum::<f64>() + SOFT * SOFT;
            for k in 0..3 {
                a[k] += d[k] * f64::from(before[4 * j + 3]) / r2.powf(1.5);
            }
        }
        for (k, a) in a.iter().enumerate() {
            let dv = f64::from(after[4 * (n + i) + k] - before[4 * (n + i) + k]);
            assert!((dv - a * f64::from(dt)).abs() < 3e-3 * a.abs() * f64::from(dt) + 3e-7, "body {i}: {dv} vs {a}");
        }
    }
}

#[test]
fn energy_and_momentum_hold_and_a_coarse_step_loses_them() {
    let drift = |dt: f32, steps: u32| {
        let mut s = sim(512)?;
        let (e0, _) = s.totals();
        s.step(dt, steps);
        let (e1, p) = s.totals();
        Some((((e1 - e0) / e0).abs(), p))
    };
    let Some((fine, p)) = drift(0.002, 500) else { return };
    let (coarse, _) = drift(0.1, 10).unwrap();
    assert!(fine < 2e-3, "energy drift {fine}");
    assert!(p < 1e-4, "net momentum {p}");
    assert!(coarse > 10.0 * fine, "the control must drift: {coarse} vs {fine}");
}

#[test]
fn it_runs_backwards() {
    let Some(mut s) = sim(256) else { return };
    let start = s.read();
    s.step(0.002, 100);
    let there = s.read();
    s.step(-0.002, 100);
    let back = s.read();
    let rms = |a: &[f32], b: &[f32]| {
        ((0..256).map(|i| (0..3).map(|k| (a[4 * i + k] - b[4 * i + k]).powi(2)).sum::<f32>()).sum::<f32>() / 256.0)
            .sqrt()
    };
    assert!(rms(&start, &there) > 0.02, "it must have moved");
    assert!(rms(&start, &back) < 1e-3, "it must come back: {}", rms(&start, &back));
}

#[test]
fn without_masses_nothing_moves() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu, wgpu::TextureFormat::Rgba8Unorm, 1);
    let xml = "<X3D version='4.1'><Scene><GaussianSplats positions='0 0 0' scales='1 1 1'/></Scene></X3D>";
    r.set_scene(&x3d_scene::parse_str(xml).unwrap());
    let Some((s, device, queue)) = r.splats_mut() else { return };
    s.step(device, queue, 0.1, 1);
    assert_eq!((s.count(), s.bodies()), (1, 0));
    assert!(!s.request(device, queue));
}

#[test]
fn splats_are_drawn_where_they_are_and_in_their_colour() {
    let Some(gpu) = gpu() else { return };
    let mut r = Renderer::new(&gpu, wgpu::TextureFormat::Rgba8Unorm, 1);
    if r.splats().is_none() {
        return;
    }
    // SH0 that decodes to pure red
    let xml = "<X3D version='4.1'><Scene><NavigationInfo headlight='false'/><Background skyColor='0 0 0'/>\
        <Viewpoint position='0 0 10'/><GaussianSplats positions='0 0 0' scales='.6 .6 .6' opacities='1' \
        sphericalHarmonicsDegree0Coef0='1.7725 -1.7725 -1.7725'/></Scene></X3D>";
    let s = x3d_scene::parse_str(xml).unwrap();
    r.set_scene(&s);
    let target = x3d_render::headless::Offscreen::new(&gpu.device, (33, 33), r.color_format());
    let camera = x3d_render::headless::camera_for(&s, None);
    r.render(&target.view, (33, 33), &camera, &RenderSettings::default());
    let img = target.read(&gpu).unwrap();
    let (mid, corner) = (img.get_pixel(16, 16).0, img.get_pixel(1, 1).0);
    assert!(mid[0] > 150 && mid[1] < 40 && mid[2] < 40, "centre {mid:?}");
    assert!(corner[0] < 12, "corner {corner:?}");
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
