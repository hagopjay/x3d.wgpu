//! `x3d-view bench`: per-pass GPU times, CPU time and culling over N frames.
//!
//! Every column names where its number came from: GPU columns come from
//! timestamp queries (with the queue's tick period and the adapter); if the
//! adapter has no `TIMESTAMP_QUERY` they are `null`, never a CPU substitute.

use std::fmt;
// 🦀 wasm32-unknown-unknown has no clock in `std`; `web-time` reads the browser's.
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use x3d_scene::Scene;

use crate::gpu::{Gpu, describe};
use crate::headless::{Offscreen, Shot, camera_for};
use crate::renderer::Renderer;
use crate::timing::{PASSES, PassTimes};

#[derive(Debug, Clone)]
pub struct BenchReport {
    pub adapter: String,
    pub period_ns: Option<f32>,
    pub frames: usize,
    /// `Renderer::set_scene` (uploads; pipelines are built lazily).
    pub set_scene_ms: f64,
    /// The first frame: pipeline creation happens here (the cache's job).
    pub first_frame_ms: f64,
    pub pipeline_cache: Option<(String, usize)>,
    pub cpu_ms: Vec<f64>,
    pub gpu: Vec<PassTimes>,
    pub draw_calls: u32,
    pub culled: u32,
    pub gpu_visible: Option<u32>,
    pub shadow_passes: u32,
    pub draws_total: usize,
    /// Each frame from record to the GPU going idle (wall clock: CPU and GPU together).
    pub frame_ms: Vec<f64>,
    /// Points in GPU point clouds (before culling), last frame.
    pub points_gpu: u32,
}

/// Render `frames` frames (orbiting 1° per frame so culling changes) and time them.
pub fn bench(gpu: &Gpu, scene: &Scene, shot: &Shot, frames: usize) -> BenchReport {
    let t0 = Instant::now();
    let mut renderer = Renderer::new(gpu, wgpu::TextureFormat::Rgba8Unorm, shot.msaa);
    renderer.set_scene(scene);
    let set_scene_ms = t0.elapsed().as_secs_f64() * 1e3;
    let target = Offscreen::new(&gpu.device, shot.size, renderer.color_format());
    let mut camera = camera_for(scene, shot.viewpoint);

    let t1 = Instant::now();
    renderer.render(&target.view, shot.size, &camera, &shot.settings);
    let _ = renderer.wait_gpu_times();
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let first_frame_ms = t1.elapsed().as_secs_f64() * 1e3;
    let pipeline_cache = renderer.save_pipeline_cache().map(|(f, n)| (f.display().to_string(), n));

    let (mut cpu_ms, mut times, mut frame_ms) = (Vec::new(), Vec::new(), Vec::new());
    let mut last = None;
    for _ in 0..frames {
        camera.yaw += 1f32.to_radians();
        let t = Instant::now();
        let stats = renderer.render(&target.view, shot.size, &camera, &shot.settings);
        cpu_ms.push(f64::from(stats.cpu_ms));
        if let Some(t) = renderer.wait_gpu_times() {
            times.push(t);
        }
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        frame_ms.push(t.elapsed().as_secs_f64() * 1e3);
        last = Some(stats);
    }
    let last = last.unwrap_or_default();
    BenchReport {
        adapter: describe(&gpu.adapter.get_info()),
        period_ns: gpu.budget.timestamps.then(|| gpu.queue.get_timestamp_period()),
        frames,
        set_scene_ms,
        first_frame_ms,
        pipeline_cache,
        cpu_ms,
        gpu: times,
        draw_calls: last.draw_calls,
        culled: last.culled,
        gpu_visible: renderer.gpu_visible(),
        shadow_passes: last.shadow_passes,
        draws_total: scene.draws.len(),
        frame_ms,
        points_gpu: last.points_gpu,
    }
}

fn stats(mut v: Vec<f64>) -> Option<(f64, f64, f64, f64)> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let pick = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
    Some((v.iter().sum::<f64>() / v.len() as f64, pick(0.5), pick(0.95), v[v.len() - 1]))
}

impl fmt::Display for BenchReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "adapter: {}", self.adapter)?;
        let source = match self.period_ns {
            Some(p) => format!("timestamp queries, {p} ns/tick"),
            None => "null: no TIMESTAMP_QUERY on this device".into(),
        };
        writeln!(
            f,
            "{:<10} {:>7} {:>9} {:>9} {:>9} {:>9}  source",
            "pass", "frames", "mean ms", "p50 ms", "p95 ms", "max ms"
        )?;
        for (p, name) in PASSES.iter().enumerate() {
            let v: Vec<f64> = self.gpu.iter().filter_map(|t| t[p]).collect();
            match stats(v.clone()) {
                Some((mean, p50, p95, max)) => writeln!(
                    f,
                    "{name:<10} {:>7} {mean:>9.3} {p50:>9.3} {p95:>9.3} {max:>9.3}  GPU, {source}",
                    v.len()
                )?,
                None => writeln!(
                    f,
                    "{name:<10} {:>7} {:>9} {:>9} {:>9} {:>9}  GPU, {source} (or pass not run)",
                    0, "null", "null", "null", "null"
                )?,
            }
        }
        if let Some((mean, p50, p95, max)) = stats(self.cpu_ms.clone()) {
            writeln!(
                f,
                "{:<10} {:>7} {mean:>9.3} {p50:>9.3} {p95:>9.3} {max:>9.3}  CPU record+submit, std::time::Instant",
                "cpu",
                self.cpu_ms.len()
            )?;
        }
        if let Some((mean, p50, p95, max)) = stats(self.frame_ms.clone()) {
            writeln!(
                f,
                "{:<10} {:>7} {mean:>9.3} {p50:>9.3} {p95:>9.3} {max:>9.3}  wall clock, record to GPU idle, Instant",
                "frame",
                self.frame_ms.len()
            )?;
        }
        if self.points_gpu > 0 {
            writeln!(f, "GPU point clouds: {} points culled and thinned in compute each frame", self.points_gpu)?;
        }
        writeln!(
            f,
            "set_scene {:.1} ms · first frame (pipelines) {:.1} ms · Instant",
            self.set_scene_ms, self.first_frame_ms
        )?;
        match &self.pipeline_cache {
            Some((file, n)) => writeln!(f, "pipeline cache: {n} bytes saved to {file}")?,
            None => writeln!(f, "pipeline cache: off (no PIPELINE_CACHE, or X3D_PIPELINE_CACHE=off)")?,
        }
        writeln!(
            f,
            "draws: {} in scene · {} issued · {} CPU-culled · GPU kept {} · {} shadow passes (last frame)",
            self.draws_total,
            self.draw_calls,
            self.culled,
            self.gpu_visible.map_or("n/a".into(), |n| n.to_string()),
            self.shadow_passes
        )
    }
}

/// `bench --points N`: refill every PointSet with `n` points of a made-up scan (rolling ground and
/// three blocks) over the PointSet's own box, coloured by height, so the GPU point-cloud path can
/// be timed with millions of points without a file that size.
pub fn densify_points(scene: &mut Scene, n: usize) -> usize {
    use glam::Vec3;
    let mut done = 0;
    for d in &mut scene.draws {
        if d.mesh.topology != x3d_scene::Topology::Points {
            continue;
        }
        let b = d.mesh.bounds;
        let (lo, size) = (b.min, (b.max - b.min).max(Vec3::splat(1e-3)));
        // A small xorshift: the same cloud every run.
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32
        };
        let points: Vec<Vec3> = (0..n)
            .map(|_| {
                let (u, w) = (rnd(), rnd());
                let (x, z) = (u * 60.0 - 30.0, w * 60.0 - 30.0);
                let mut h = 1.2 * (x * 0.08).sin() * (z * 0.07).cos() + 0.6 * (x * 0.21 + 1.3).sin();
                for (bx, bz, bw, bd, bh) in [(-12.0, -8.0, 6.0, 5.0, 6.0), (10.0, -14.0, 5.0, 7.0, 9.0)] {
                    if (x - bx).abs() < bw / 2.0 && (z - bz).abs() < bd / 2.0 {
                        h += bh;
                    }
                }
                let t = Vec3::new(u, ((h + 2.0) / 11.0).clamp(0.0, 1.0), w);
                lo + t * size
            })
            .collect();
        let colors: Vec<glam::Vec4> = (points.iter())
            .map(|p| {
                let t = ((p.y - lo.y) / size.y).clamp(0.0, 1.0);
                glam::Vec4::new(0.25 + 0.6 * t, 0.5 - 0.2 * t, 0.2 + 0.5 * t, 1.0)
            })
            .collect();
        let mut mesh = x3d_scene::geometry::point_set(&points, Some(&colors));
        mesh.label = format!("{} (refilled with {n} points)", d.mesh.label);
        d.mesh = std::sync::Arc::new(mesh);
        done += 1;
    }
    done
}
