//! Particle-mesh gravity on the GPU against the same arithmetic in f64 on the CPU.
//! Each check has a control that changes one thing and must fail it.
#![allow(clippy::unwrap_used, clippy::needless_range_loop)]

use std::f64::consts::PI;
use x3d_render::Gpu;
use x3d_render::pm::ParticleMesh;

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

fn rng(seed: u32) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        f64::from(s >> 8) / 16777216.0 - 0.5
    }
}

// ---- the CPU reference, f64 throughout ----

fn fft_line(re: &mut [f64], im: &mut [f64], inv: bool) {
    let n = re.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inv { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        for i in (0..n).step_by(len) {
            for j in 0..len / 2 {
                let t = sign * 2.0 * PI * j as f64 / len as f64;
                let (c, s) = (t.cos(), t.sin());
                let (u, v) = (i + j, i + j + len / 2);
                let (x, y) = (re[v] * c - im[v] * s, re[v] * s + im[v] * c);
                re[v] = re[u] - x;
                im[v] = im[u] - y;
                re[u] += x;
                im[u] += y;
            }
        }
        len <<= 1;
    }
    if inv {
        re.iter_mut().chain(im.iter_mut()).for_each(|q| *q /= n as f64);
    }
}

fn fft3(re: &mut [f64], im: &mut [f64], n: usize, inv: bool) {
    let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
    for st in [1, n, n * n] {
        for o in 0..n * n {
            let base = match st {
                1 => o * n,
                s if s == n => (o / n) * n * n + o % n,
                _ => o,
            };
            for i in 0..n {
                a[i] = re[base + i * st];
                b[i] = im[base + i * st];
            }
            fft_line(&mut a, &mut b, inv);
            for i in 0..n {
                re[base + i * st] = a[i];
                im[base + i * st] = b[i];
            }
        }
    }
}

struct Cpu {
    n: usize,
    l: f64,
    x: Vec<f64>,
    p: Vec<f64>,
}

impl Cpu {
    fn cic(&self, i: usize) -> ([usize; 3], [f64; 3]) {
        let f = self.n as f64 / self.l;
        let mut c = [0; 3];
        let mut t = [0.0; 3];
        for k in 0..3 {
            let a = self.x[3 * i + k] * f - 0.5 + self.n as f64;
            c[k] = a.floor() as usize;
            t[k] = a - a.floor();
        }
        (c, t)
    }
    fn corners(&self, i: usize) -> Vec<(usize, f64)> {
        let (n, (c, t)) = (self.n, self.cic(i));
        (0..8)
            .map(|o| {
                let d = [o & 1, (o >> 1) & 1, o >> 2];
                let w: f64 = (0..3).map(|k| if d[k] == 1 { t[k] } else { 1.0 - t[k] }).product();
                let g = [(c[0] + d[0]) % n, (c[1] + d[1]) % n, (c[2] + d[2]) % n];
                ((g[2] * n + g[1]) * n + g[0], w)
            })
            .collect()
    }
    fn kick(&mut self, coef: f64) {
        let (n, np) = (self.n, self.x.len() / 3);
        let cells = n * n * n;
        let mut re = vec![-1.0; cells];
        for i in 0..np {
            for (g, w) in self.corners(i) {
                re[g] += w;
            }
        }
        let mut im = vec![0.0; cells];
        fft3(&mut re, &mut im, n, false);
        for c in 0..cells {
            let v = [c % n, (c / n) % n, c / (n * n)];
            let s2: f64 = v.iter().map(|&q| (PI * q as f64 / n as f64).sin().powi(2)).sum();
            let k2 = 4.0 * (n as f64 / self.l).powi(2) * s2;
            let g = if k2 > 0.0 { coef / k2 } else { 0.0 };
            re[c] *= g;
            im[c] *= g;
        }
        fft3(&mut re, &mut im, n, true);
        let at = |i: usize, j: usize, k: usize| re[((k % n) * n + j % n) * n + i % n];
        let h = n as f64 / self.l * 0.5;
        let mut force = vec![[0.0; 3]; cells];
        for c in 0..cells {
            let (i, j, k) = (c % n + n, (c / n) % n + n, c / (n * n) + n);
            force[c] = [
                -(at(i + 1, j, k) - at(i - 1, j, k)) * h,
                -(at(i, j + 1, k) - at(i, j - 1, k)) * h,
                -(at(i, j, k + 1) - at(i, j, k - 1)) * h,
            ];
        }
        for i in 0..np {
            for (g, w) in self.corners(i) {
                for k in 0..3 {
                    self.p[3 * i + k] += force[g][k] * w;
                }
            }
        }
    }
    fn step(&mut self, kicks: [f64; 2], drift: f64) {
        if kicks[0] != 0.0 {
            self.kick(kicks[0]);
        }
        let l = self.l;
        for (x, p) in self.x.iter_mut().zip(&self.p) {
            *x = ((*x + p * drift) % l + l) % l;
        }
        if kicks[1] != 0.0 {
            self.kick(kicks[1]);
        }
    }
}

// ---- checks ----

#[test]
fn the_gpu_fft_matches_f64_and_comes_back() {
    let Some(g) = gpu() else { return };
    let n = 32usize;
    let cells = n * n * n;
    let mut r = rng(7);
    let data: Vec<[f32; 2]> = (0..cells).map(|_| [r() as f32, r() as f32]).collect();
    let dummy = vec![0.5f32; 3 * cells];
    let mut pm = ParticleMesh::new(&g.device, &g.queue, n as u32, 1.0, &dummy, &dummy).unwrap();
    let read = |pm: &mut ParticleMesh| {
        assert!(pm.request(&g.device, &g.queue, true));
        g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        pm.poll().unwrap()
    };
    pm.fft_grid(&g.device, &g.queue, &data, false);
    let got = read(&mut pm);
    let (mut re, mut im): (Vec<f64>, Vec<f64>) = data.iter().map(|c| (f64::from(c[0]), f64::from(c[1]))).unzip();
    fft3(&mut re, &mut im, n, false);
    let scale = re.iter().chain(&im).map(|q| q * q).sum::<f64>().sqrt();
    let err = |re: &[f64], im: &[f64]| {
        (0..cells)
            .map(|c| (f64::from(got[2 * c]) - re[c]).powi(2) + (f64::from(got[2 * c + 1]) - im[c]).powi(2))
            .sum::<f64>()
            .sqrt()
            / scale
    };
    let e = err(&re, &im);
    eprintln!("fft {n}³: relative rms error {e:.2e}");
    assert!(e < 1e-6, "forward FFT off by {e}");
    // Control: the conjugate transform (the opposite twiddle sign) must not pass.
    let (mut cr, mut ci): (Vec<f64>, Vec<f64>) = data.iter().map(|c| (f64::from(c[0]), f64::from(c[1]))).unzip();
    fft3(&mut cr, &mut ci, n, true);
    cr.iter_mut().chain(ci.iter_mut()).for_each(|q| *q *= cells as f64);
    let ctl = err(&cr, &ci);
    assert!(ctl > 1e3 * e.max(1e-9), "control must fail: {ctl}");
    // Round trip.
    let back: Vec<[f32; 2]> = got.chunks(2).map(|c| [c[0], c[1]]).collect();
    pm.fft_grid(&g.device, &g.queue, &back, true);
    let rt = read(&mut pm);
    let d = (0..cells)
        .map(|c| (rt[2 * c] - data[c][0]).abs().max((rt[2 * c + 1] - data[c][1]).abs()))
        .fold(0.0f32, f32::max);
    eprintln!("round trip: largest difference {d:.2e}");
    assert!(d < 1e-5, "round trip off by {d}");
}

/// A lattice, one particle per cell, nudged by smooth random waves: the shape of a Zel'dovich start.
fn start(n: usize, l: f64, amp: f64) -> Cpu {
    let mut r = rng(11);
    let waves: Vec<([f64; 3], [f64; 3], f64)> = (0..12)
        .map(|_| {
            let k = [(r() * 6.0).round(), (r() * 6.0).round(), (r() * 6.0).round()];
            ([k[0] * 2.0 * PI / l, k[1] * 2.0 * PI / l, k[2] * 2.0 * PI / l], [r(), r(), r()], r() * 2.0 * PI)
        })
        .collect();
    let h = l / n as f64;
    let mut x = Vec::new();
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let q = [(i as f64 + 0.5) * h, (j as f64 + 0.5) * h, (k as f64 + 0.5) * h];
                for c in 0..3 {
                    let d: f64 = waves
                        .iter()
                        .map(|(kv, a, ph)| a[c] * (kv[0] * q[0] + kv[1] * q[1] + kv[2] * q[2] + ph).sin())
                        .sum();
                    x.push(((q[c] + amp * h * d) % l + l) % l);
                }
            }
        }
    }
    let p = vec![0.0; x.len()];
    Cpu { n, l, x, p }
}

#[test]
fn mesh_steps_match_f64_and_gravity_is_felt() {
    let Some(g) = gpu() else { return };
    let (n, l) = (32usize, 100.0);
    let mut cpu = start(n, l, 0.6);
    let to32 = |a: &[f64]| a.iter().map(|&q| q as f32).collect::<Vec<_>>();
    let mut pm = ParticleMesh::new(&g.device, &g.queue, n as u32, l as f32, &to32(&cpu.x), &to32(&cpu.p)).unwrap();
    let mut free = Cpu { n, l, x: cpu.x.clone(), p: cpu.p.clone() };
    // Gentle: particles move about a cell in 8 steps, before orbits cross and amplify f32 rounding.
    let (kicks, drift) = ([-0.01, -0.01], 1.0);
    for _ in 0..8 {
        pm.step(&g.device, &g.queue, [kicks[0] as f32, kicks[1] as f32], drift as f32);
        cpu.step(kicks, drift);
        free.step([0.0, 0.0], drift);
    }
    assert!(pm.request(&g.device, &g.queue, false));
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let out = pm.poll().unwrap();
    let np = n * n * n;
    let h = l / n as f64;
    let wrap = |d: f64| d - l * (d / l).round();
    let dist = |o: &Cpu| {
        (0..np)
            .map(|i| (0..3).map(|k| wrap(f64::from(out[4 * i + k]) - o.x[3 * i + k]).powi(2)).sum::<f64>().sqrt())
            .fold(0.0, f64::max)
            / h
    };
    let moved = (0..np)
        .map(|i| (0..3).map(|k| wrap(cpu.x[3 * i + k] - free.x[3 * i + k]).powi(2)).sum::<f64>().sqrt())
        .fold(0.0, f64::max)
        / h;
    let (d, ctl) = (dist(&cpu), dist(&free));
    eprintln!(
        "after 8 steps: GPU vs f64 {d:.2e} cells; gravity moved particles up to {moved:.3} cells; GPU vs no gravity {ctl:.3}"
    );
    assert!(moved > 0.2, "the test must be strong enough to see gravity: {moved}");
    assert!(d < 1e-3, "GPU and f64 differ by {d} cells");
    assert!(ctl > 100.0 * d, "control (no gravity) must fail: {ctl}");
    // Momentum: cloud-in-cell both ways with a centred difference has no self-force, so the total stays put.
    let tot: Vec<f64> = (0..3).map(|k| (0..np).map(|i| f64::from(out[4 * (np + i) + k])).sum::<f64>()).collect();
    let gross: f64 =
        (0..np).map(|i| (0..3).map(|k| f64::from(out[4 * (np + i) + k]).powi(2)).sum::<f64>().sqrt()).sum();
    let net = tot.iter().map(|q| q * q).sum::<f64>().sqrt() / gross;
    eprintln!("net momentum / gross {net:.2e}");
    assert!(net < 1e-4, "momentum not conserved: {net}");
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
