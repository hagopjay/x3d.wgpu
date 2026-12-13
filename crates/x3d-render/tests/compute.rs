//! S4, compute ROUTEs: a `Script` with WGSL code (tests/fixtures/gravity.wgsl) bound to a
//! GaussianSplats' positions, velocity and mass, dispatched by a ROUTE from a TimeSensor.
//!
//! Witnesses:
//!   1. one routed event is one leapfrog step, equal to the same step done in f64 over all pairs;
//!   2. 300 routed steps track the hard-wired splat gravity (src/splats.rs, a different kernel
//!      with tiled sums) to a small bound, and the result can be written back to the scene;
//!   3. with no ROUTE nothing is dispatched.
//!
//! Controls:
//!   A. the kernel with one word changed (`s +=` to `s -=`: repulsion) fails witness 1;
//!   B. a bind to a field the host does not offer is refused at load, and a kernel whose WGSL
//!      asks to write a read-only bind is refused with the GPU's validation message.
#![allow(clippy::unwrap_used, clippy::needless_range_loop)]

use x3d_render::compute::ComputeHost;
use x3d_render::{Gpu, Renderer};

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
const DT: f32 = 1e-3;

fn kernel() -> String {
    std::fs::read_to_string(format!("{}/tests/fixtures/gravity.wgsl", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

/// The rotating cloud of tests/splats.rs, plus (optionally) the gravity Script and its ROUTE.
fn scene(n: usize, script: &str, route: bool) -> String {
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
    let route = if route { "<ROUTE fromNode='Clock' fromField='time' toNode='Gravity' toField='tick'/>" } else { "" };
    format!(
        "<X3D version='4.1'><Scene><GaussianSplats DEF='Cloud' positions='{}' scales='{}' opacities='{}'>\
         <MetadataFloat name='velocity' value='{}'/><MetadataFloat name='mass' value='{}'/>\
         <MetadataFloat name='softening' value='{SOFT}'/></GaussianSplats>\
         <TimeSensor DEF='Clock' loop='true'/>{script}{route}</Scene></X3D>",
        flat(&x),
        vec!["0.02 0.02 0.02"; n].join(" "),
        vec!["1"; n].join(" "),
        flat(&v),
        vec![format!("{:.9}", 1.0 / n as f64); n].join(" "),
    )
}

fn gravity_script(mass_access: &str, extra_bind: &str) -> String {
    format!(
        "<Script DEF='Gravity' url='\"gravity.wgsl\"'>\
         <field name='dt' type='SFFloat' accessType='inputOutput' value='{DT}'/>\
         <field name='softening' type='SFFloat' accessType='initializeOnly' value='{SOFT}'/>\
         <field name='tick' type='SFTime' accessType='inputOnly'/>\
         <field name='done' type='SFTime' accessType='outputOnly'/>\
         <MetadataString name='bind' value='\"Cloud\" \"positions\" \"rw\"'/>\
         <MetadataString name='bind' value='\"Cloud\" \"velocity\" \"rw\"'/>\
         <MetadataString name='bind' value='\"Cloud\" \"mass\" \"{mass_access}\"'/>{extra_bind}\
         <MetadataString name='entries' value='\"kick\" \"drift\" \"kick\"'/>\
         </Script>"
    )
}

struct Run {
    x0: Vec<f32>,
    v0: Vec<f32>,
    m: Vec<f32>,
    x: Vec<f32>,
    v: Vec<f32>,
    dispatches: u64,
    receipt: Vec<String>,
}

fn run(gpu: &Gpu, n: usize, wgsl: &str, route: bool, steps: usize) -> (x3d_scene::Scene, ComputeHost, Run) {
    let mut s = x3d_scene::parse_str(&scene(n, &gravity_script("r", ""), route)).unwrap();
    let mut host = ComputeHost::new(&gpu.device, &gpu.queue, &s, |u| (u == "gravity.wgsl").then(|| wgsl.to_owned()));
    let flat = |v: &[glam::Vec3]| v.iter().flat_map(glam::Vec3::to_array).collect::<Vec<f32>>();
    let (x0, v0, m) = (flat(&s.splats[0].position), flat(&s.splats[0].velocity), s.splats[0].mass.clone());
    for k in 0..steps {
        s.advance_with(k as f64 * f64::from(DT), Some(&mut host));
    }
    let run = Run {
        x0,
        v0,
        m,
        x: host.read("Gravity", "positions").unwrap_or_default(),
        v: host.read("Gravity", "velocity").unwrap_or_default(),
        dispatches: host.dispatches("Gravity"),
        receipt: host.receipt.clone(),
    };
    (s, host, run)
}

fn accel(x: &[f64], m: &[f32], i: usize) -> [f64; 3] {
    let mut a = [0.0; 3];
    for j in 0..m.len() {
        let d: Vec<f64> = (0..3).map(|k| x[3 * j + k] - x[3 * i + k]).collect();
        let r2: f64 = d.iter().map(|q| q * q).sum::<f64>() + SOFT * SOFT;
        for k in 0..3 {
            a[k] += d[k] * f64::from(m[j]) / r2.powf(1.5);
        }
    }
    a
}

/// The largest error of one GPU step against the same kick-drift-kick in f64 from the same
/// f32 start: (position error, velocity-change error relative to the change).
fn step_error(r: &Run) -> (f64, f64) {
    let (n, dt) = (r.m.len(), f64::from(DT));
    let x0: Vec<f64> = r.x0.iter().map(|&q| f64::from(q)).collect();
    let mut v1 = vec![0.0; 3 * n];
    for i in 0..n {
        let a = accel(&x0, &r.m, i);
        for k in 0..3 {
            v1[3 * i + k] = f64::from(r.v0[3 * i + k]) + 0.5 * dt * a[k];
        }
    }
    let x1: Vec<f64> = (0..3 * n).map(|q| x0[q] + dt * v1[q]).collect();
    let (mut ex, mut ev) = (0.0f64, 0.0f64);
    for i in 0..n {
        let a = accel(&x1, &r.m, i);
        for k in 0..3 {
            let q = 3 * i + k;
            ex = ex.max((f64::from(r.x[q]) - x1[q]).abs());
            let want = v1[q] + 0.5 * dt * a[k] - f64::from(r.v0[q]);
            let got = f64::from(r.v[q] - r.v0[q]);
            ev = ev.max((got - want).abs() / (want.abs() + 1e-4));
        }
    }
    (ex, ev)
}

#[test]
fn one_routed_event_is_one_leapfrog_step_of_the_all_pairs_sums() {
    let Some(gpu) = gpu() else { return };
    let (_, _, r) = run(&gpu, 130, &kernel(), true, 1);
    let (ex, ev) = step_error(&r);
    eprintln!(
        "1 routed step, 130 bodies: dispatches {}, |x - f64| max {ex:e}, velocity change rel. error max {ev:e}",
        r.dispatches
    );
    assert!(r.receipt.is_empty(), "{:?}", r.receipt);
    assert_eq!(r.dispatches, 1, "the ROUTE fired the kernel once");
    assert!(r.x.iter().zip(&r.x0).any(|(a, b)| a != b), "the kernel moved the bodies");
    assert!(ex < 1e-6, "positions agree with f64: {ex}");
    assert!(ev < 3e-3, "velocity changes agree with f64 (tests/splats.rs bound): {ev}");
}

#[test]
fn routed_steps_track_the_hard_wired_splat_gravity_and_write_back() {
    let Some(gpu) = gpu() else { return };
    let (n, steps) = (130, 300);
    let (mut s, host, r) = run(&gpu, n, &kernel(), true, steps);
    // The hard-wired path (src/splats.rs): tiled sums, its own kernels.
    let mut renderer = Renderer::new(&gpu, wgpu::TextureFormat::Rgba8Unorm, 1);
    renderer.set_scene(&x3d_scene::parse_str(&scene(n, "", false)).unwrap());
    let (sp, device, queue) = renderer.splats_mut().unwrap();
    sp.step(device, queue, DT, steps as u32);
    let (sp, device, queue) = renderer.splats_mut().unwrap();
    assert!(sp.request(device, queue));
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let wired = renderer.splats_mut().unwrap().0.poll().unwrap();
    let (mut dx, mut moved) = (0.0f32, 0.0f32);
    for i in 0..n {
        for k in 0..3 {
            dx = dx.max((r.x[3 * i + k] - wired[4 * i + k]).abs());
            moved = moved.max((r.x[3 * i + k] - r.x0[3 * i + k]).abs());
        }
    }
    let same_bits = (0..n).all(|i| (0..3).all(|k| r.x[3 * i + k].to_bits() == wired[4 * i + k].to_bits()));
    eprintln!(
        "{steps} routed steps vs hard-wired: max |Δx| {dx:e} (bit for bit: {same_bits}); bodies moved up to {moved:.4}; \
         dispatches {}",
        r.dispatches
    );
    assert_eq!(r.dispatches, steps as u64);
    assert!(moved > 0.05, "the cloud really moved: {moved}");
    // Bit-for-bit equality was seen on Metal (the compiler may reassociate the tiled sums);
    // other GPUs may round differently, so the bound is what is asserted. One step fewer on
    // the hard-wired side gives 7e-4 here, so the bound does see a missed step.
    assert!(dx < 1e-4, "two different kernels, one integrator: {dx}");
    host.write_back(&mut s);
    assert_eq!(s.splats[0].position[7].to_array(), [r.x[21], r.x[22], r.x[23]], "written back to the scene");
}

#[test]
fn without_the_route_nothing_is_dispatched() {
    let Some(gpu) = gpu() else { return };
    let (_, _, r) = run(&gpu, 130, &kernel(), false, 10);
    assert_eq!(r.dispatches, 0);
    assert_eq!(r.x, r.x0, "the bodies stay put");
}

#[test]
fn control_a_one_word_changed_in_the_kernel_fails_the_step_witness() {
    let Some(gpu) = gpu() else { return };
    let src = kernel();
    let mutated = src.replacen("s += d *", "s -= d *", 1);
    assert_ne!(mutated, src);
    let (_, _, r) = run(&gpu, 130, &mutated, true, 1);
    let (ex, ev) = step_error(&r);
    eprintln!("control (s += to s -=): |x - f64| max {ex:e}, velocity change rel. error max {ev:e}");
    assert!(ev > 3e-3, "the witness must see repulsion: {ev}");
}

#[test]
fn control_b_bad_binds_are_refused_at_load() {
    let Some(gpu) = gpu() else { return };
    // A field the host does not offer: the loader drops the bind and says so.
    let bad = gravity_script("r", "").replace("\"Cloud\" \"mass\" \"r\"", "\"Cloud\" \"opacities\" \"r\"");
    let s = x3d_scene::parse_str(&scene(130, &bad, true)).unwrap();
    let said = format!("{:?}", s.report);
    assert!(said.contains("Script bind to GaussianSplats.opacities"), "{said}");
    assert_eq!(s.scripts[0].binds.len(), 2, "only positions and velocity are bound");
    // A kernel that writes a bind declared read-only: the GPU's validation refuses it.
    let wgsl = kernel().replace("var<storage, read> m", "var<storage, read_write> m");
    let s = x3d_scene::parse_str(&scene(130, &gravity_script("r", ""), true)).unwrap();
    let host = ComputeHost::new(&gpu.device, &gpu.queue, &s, |_| Some(wgsl.clone()));
    eprintln!("refused: {:?}", host.receipt);
    assert_eq!(host.running(), 0);
    assert!(host.receipt[0].starts_with("Script Gravity: refused:"), "{:?}", host.receipt);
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
