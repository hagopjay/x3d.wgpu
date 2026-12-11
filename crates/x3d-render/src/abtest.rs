//! `x3d-view abtest`: what a renderer feature costs, and what it changes on screen.
//!
//! 🎨 A feature has two sides, A (usually off) and B (on). For each scene and
//! feature we render the same orbit with each side, in alternating rounds
//! (A B, B A, A B …) so that warm-up, clocks and thermal drift land on both
//! sides equally. Each round builds a fresh renderer, so set-up and first-frame
//! (pipeline) costs are measured too. Then one still of each side is diffed,
//! so a feature that costs time but changes nothing (or the other way round)
//! shows up at once.
//!
//! The verdict compares medians, with a 95 % bootstrap interval on the ratio:
//! "B is slower" only when the whole interval is above +1 %. Every number keeps
//! its source, as in `bench`: GPU times are timestamp queries or `null`.

use std::fmt;
use std::fmt::Write as _;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use clap::ValueEnum;
use image::RgbaImage;
use x3d_scene::Scene;

use crate::cull::Cull;
use crate::diff::{Diff, diff, heatmap};
use crate::gpu::{Gpu, describe};
use crate::headless::{Offscreen, ReadbackError, Shot, camera_for, render_scene};
use crate::renderer::{IblModel, Renderer, ToneMap};
use crate::timing::{PASSES, PassTimes};

/// One side of a comparison.
#[derive(Debug, Clone)]
pub struct Side {
    pub label: String,
    pub shot: Shot,
}

/// A feature to switch: A, then B.
#[derive(Debug, Clone)]
pub struct Feature {
    pub name: String,
    pub about: String,
    pub a: Side,
    pub b: Side,
}

/// The built-in features: (name, what it shows, A patch, B patch). Patches apply on top of the
/// command line's settings, in the `key=value,…` form of [`patch`].
pub const PRESETS: [(&str, &str, &str, &str); 9] = [
    ("cull", "CPU frustum culling against drawing everything", "cull=off", "cull=cpu"),
    ("gpu-cull", "culling in a compute pass with indirect draws, against the CPU", "cull=cpu", "cull=gpu"),
    ("shadows", "shadow maps (cascades for the sun)", "shadows=off", "shadows=on"),
    ("msaa", "4× multisampling against none", "msaa=1", "msaa=4"),
    ("hdr", "the HDR path with ACES tone mapping", "tone-map=off", "tone-map=aces"),
    ("bloom", "bloom on top of the HDR path", "tone-map=aces,bloom=0", "tone-map=aces,bloom=0.15"),
    ("taa", "temporal anti-aliasing", "taa=off", "taa=on"),
    ("ao", "ground-truth ambient occlusion", "ao=0", "ao=1"),
    ("oit", "weighted-blended order-independent transparency against sorting", "oit=off", "oit=on"),
];

/// The built-in feature `name`, on top of `base`.
pub fn preset(name: &str, base: &Shot) -> Result<Feature, String> {
    let (n, about, a, b) = PRESETS
        .iter()
        .find(|p| p.0 == name)
        .ok_or_else(|| format!("no feature {name:?}; known: {}", PRESETS.map(|p| p.0).join(", ")))?;
    Ok(Feature {
        name: (*n).into(),
        about: (*about).into(),
        a: Side { label: (*a).into(), shot: patch(base, a)? },
        b: Side { label: (*b).into(), shot: patch(base, b)? },
    })
}

/// A user's own pair: `--a "cull=off,msaa=1" --b "cull=gpu"`.
pub fn custom(base: &Shot, a: &str, b: &str) -> Result<Feature, String> {
    Ok(Feature {
        name: "custom".into(),
        about: format!("{a} against {b}"),
        a: Side { label: a.into(), shot: patch(base, a)? },
        b: Side { label: b.into(), shot: patch(base, b)? },
    })
}

fn on(v: &str) -> Result<bool, String> {
    match v {
        "on" | "true" | "1" | "yes" => Ok(true),
        "off" | "false" | "0" | "no" => Ok(false),
        _ => Err(format!("{v:?} is not on/off")),
    }
}

fn num(v: &str) -> Result<f32, String> {
    v.parse().map_err(|_| format!("{v:?} is not a number"))
}

fn pick<T: ValueEnum>(v: &str) -> Result<T, String> {
    T::from_str(v, true)
}

/// `base` with `spec` applied: comma-separated `key=value` pairs. Keys: cull (off, cpu, gpu),
/// shadows, taa, oit, wireframe (on/off), ao, bloom, bloom-threshold, exposure (numbers),
/// tone-map (off, aces, agx), ibl (single, split, multi), msaa (1 or 4).
pub fn patch(base: &Shot, spec: &str) -> Result<Shot, String> {
    let mut shot = base.clone();
    for pair in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').ok_or_else(|| format!("{pair:?} is not key=value"))?;
        match k.trim().replace('_', "-").as_str() {
            "cull" => shot.settings.cull = pick::<Cull>(v)?,
            "shadows" => shot.settings.shadows = on(v)?,
            "taa" => shot.settings.taa = on(v)?,
            "oit" => shot.settings.oit = on(v)?,
            "wireframe" => shot.settings.wireframe = on(v)?,
            "ao" => shot.settings.ao = num(v)?,
            "bloom" => shot.settings.bloom = num(v)?,
            "bloom-threshold" => shot.settings.bloom_threshold = num(v)?,
            "exposure" => shot.settings.exposure = num(v)?,
            "tone-map" => shot.settings.tone_map = pick::<ToneMap>(v)?,
            "ibl" => shot.settings.ibl = pick::<IblModel>(v)?,
            "msaa" => match v {
                "1" | "4" => shot.msaa = v.parse().unwrap_or(1),
                _ => return Err(format!("msaa={v}: 1 or 4")),
            },
            other => return Err(format!("unknown setting {other:?}")),
        }
    }
    Ok(shot)
}

/// What one side measured, over every round.
#[derive(Debug, Clone, Default)]
pub struct Run {
    /// Wall time per frame: record, submit and wait for the GPU (`Instant`).
    pub frame_ms: Vec<f64>,
    /// Recording and submitting only (the renderer's own `Instant`).
    pub cpu_ms: Vec<f64>,
    /// Timestamp queries per pass; empty when the device has none.
    pub gpu: Vec<PassTimes>,
    /// `Renderer::new` + `set_scene`, once per round.
    pub set_scene_ms: Vec<f64>,
    /// The first frame of each round (pipelines are built here).
    pub first_frame_ms: Vec<f64>,
    pub draw_calls: u32,
    pub culled: u32,
}

impl Run {
    /// GPU time per frame, all timed passes added up.
    pub fn gpu_total(&self) -> Vec<f64> {
        self.gpu.iter().map(|t| t.iter().flatten().sum()).collect()
    }
    fn pass(&self, p: usize) -> Vec<f64> {
        self.gpu.iter().filter_map(|t| t[p]).collect()
    }
}

/// Run `frames` frames of `shot`, orbiting 1° per frame from the starting camera, adding to `run`.
fn measure(gpu: &Gpu, scene: &Scene, shot: &Shot, frames: usize, run: &mut Run) {
    let t0 = Instant::now();
    let mut renderer = Renderer::new(gpu, wgpu::TextureFormat::Rgba8Unorm, shot.msaa);
    renderer.set_scene(scene);
    run.set_scene_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    let target = Offscreen::new(&gpu.device, shot.size, renderer.color_format());
    let mut camera = camera_for(scene, shot.viewpoint);
    let particles = !scene.particles.is_empty();

    let t1 = Instant::now();
    renderer.render(&target.view, shot.size, &camera, &shot.settings);
    let _ = renderer.wait_gpu_times();
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    run.first_frame_ms.push(t1.elapsed().as_secs_f64() * 1e3);

    for k in 0..frames {
        camera.yaw += 1f32.to_radians();
        let t = Instant::now();
        if particles {
            renderer.advance_particles(scene, (k + 1) as f64 / 60.0);
        }
        let stats = renderer.render(&target.view, shot.size, &camera, &shot.settings);
        let times = renderer.wait_gpu_times();
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        run.frame_ms.push(t.elapsed().as_secs_f64() * 1e3);
        run.cpu_ms.push(f64::from(stats.cpu_ms));
        run.gpu.extend(times);
        run.draw_calls = stats.draw_calls;
        run.culled = stats.culled;
    }
}

/// Thumbnails of both sides and where they differ, as PNG bytes.
#[derive(Debug, Clone)]
pub struct Look {
    /// Full-size comparison; a pixel counts as changed past 2 levels (the llvmpipe golden tolerance).
    pub diff: Diff,
    pub a_png: Vec<u8>,
    pub b_png: Vec<u8>,
    pub heat_png: Vec<u8>,
}

/// Images no wider than this go into the report.
const THUMB: u32 = 480;

fn png(image: &RgbaImage) -> Vec<u8> {
    let mut out = std::io::Cursor::new(Vec::new());
    image.write_to(&mut out, image::ImageFormat::Png).expect("PNG encoding into memory");
    out.into_inner()
}

fn thumb(image: &RgbaImage) -> RgbaImage {
    if image.width() <= THUMB {
        return image.clone();
    }
    let h = (u64::from(image.height()) * u64::from(THUMB) / u64::from(image.width())).max(1) as u32;
    image::imageops::resize(image, THUMB, h, image::imageops::FilterType::Triangle)
}

/// Shrinks a heat map keeping each block's brightest pixel, so one changed pixel stays visible.
fn max_pool(heat: &RgbaImage) -> RgbaImage {
    if heat.width() <= THUMB {
        return heat.clone();
    }
    let step = heat.width().div_ceil(THUMB);
    let (w, h) = (heat.width().div_ceil(step), heat.height().div_ceil(step));
    RgbaImage::from_fn(w, h, |x, y| {
        let mut best = image::Rgba([0, 0, 0, 255]);
        for yy in y * step..((y + 1) * step).min(heat.height()) {
            for xx in x * step..((x + 1) * step).min(heat.width()) {
                let p = *heat.get_pixel(xx, yy);
                if u16::from(p[0]) + u16::from(p[1]) > u16::from(best[0]) + u16::from(best[1]) {
                    best = p;
                }
            }
        }
        best
    })
}

fn look(gpu: &Gpu, scene: &Scene, f: &Feature) -> Result<Look, ReadbackError> {
    let a = render_scene(gpu, scene, &f.a.shot)?;
    let b = render_scene(gpu, scene, &f.b.shot)?;
    let d = diff(&a, &b, 2).expect("both sides render at the same size");
    Ok(Look { diff: d, a_png: png(&thumb(&a)), b_png: png(&thumb(&b)), heat_png: png(&max_pool(&heatmap(&a, &b, 2))) })
}

/// One scene, one feature.
#[derive(Debug, Clone)]
pub struct Case {
    pub scene: String,
    pub feature: Feature,
    pub a: Run,
    pub b: Run,
    pub look: Option<Look>,
}

/// Measure `feature` on `scene`: `rounds` rounds of `frames / rounds` frames per side, alternating
/// which side goes first; then (with `images`) one still per side, diffed.
pub fn run_case(
    gpu: &Gpu,
    scene: &Scene,
    name: &str,
    feature: &Feature,
    frames: usize,
    rounds: usize,
    images: bool,
) -> Result<Case, ReadbackError> {
    let rounds = rounds.max(1);
    let per = frames.div_ceil(rounds).max(1);
    let (mut a, mut b) = (Run::default(), Run::default());
    for r in 0..rounds {
        if r % 2 == 0 {
            measure(gpu, scene, &feature.a.shot, per, &mut a);
            measure(gpu, scene, &feature.b.shot, per, &mut b);
        } else {
            measure(gpu, scene, &feature.b.shot, per, &mut b);
            measure(gpu, scene, &feature.a.shot, per, &mut a);
        }
    }
    let look = if images { Some(look(gpu, scene, feature)?) } else { None };
    Ok(Case { scene: name.into(), feature: feature.clone(), a, b, look })
}

/// How B compares with A on one measure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Change {
    pub a_median: f64,
    pub b_median: f64,
    /// B / A − 1 at the medians.
    pub ratio: f64,
    /// 95 % bootstrap interval of `ratio`.
    pub low: f64,
    pub high: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Faster,
    Slower,
    Same,
}

/// Changes inside ±1 % are noise even when the interval is narrow.
const NOISE: f64 = 0.01;

impl Change {
    pub fn verdict(&self) -> Verdict {
        if self.high < -NOISE {
            Verdict::Faster
        } else if self.low > NOISE {
            Verdict::Slower
        } else {
            Verdict::Same
        }
    }
    pub fn words(&self) -> String {
        let pct = |x: f64| format!("{:+.1} %", 100.0 * x);
        match self.verdict() {
            Verdict::Faster => format!("B faster, {} ({} to {})", pct(self.ratio), pct(self.low), pct(self.high)),
            Verdict::Slower => format!("B slower, {} ({} to {})", pct(self.ratio), pct(self.low), pct(self.high)),
            Verdict::Same => format!("no clear change, {} ({} to {})", pct(self.ratio), pct(self.low), pct(self.high)),
        }
    }
}

pub fn median(v: &[f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    Some(if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) })
}

fn quantile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[((s.len() - 1) as f64 * q).round() as usize]
}

/// xorshift64*: a fixed seed, so a report is reproducible from its samples.
struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % n
    }
}

/// B against A, with a bootstrap interval from 1000 resamples. `None` when either side is empty.
pub fn compare(a: &[f64], b: &[f64]) -> Option<Change> {
    let (ma, mb) = (median(a)?, median(b)?);
    if ma <= 0.0 {
        return None;
    }
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut ratios = Vec::with_capacity(1000);
    let (mut ra, mut rb) = (vec![0.0; a.len()], vec![0.0; b.len()]);
    for _ in 0..1000 {
        for x in &mut ra {
            *x = a[rng.below(a.len())];
        }
        for x in &mut rb {
            *x = b[rng.below(b.len())];
        }
        let (sa, sb) = (median(&ra).unwrap_or(ma), median(&rb).unwrap_or(mb));
        if sa > 0.0 {
            ratios.push(sb / sa - 1.0);
        }
    }
    Some(Change {
        a_median: ma,
        b_median: mb,
        ratio: mb / ma - 1.0,
        low: quantile(&ratios, 0.025),
        high: quantile(&ratios, 0.975),
    })
}

impl Case {
    pub fn frame(&self) -> Option<Change> {
        compare(&self.a.frame_ms, &self.b.frame_ms)
    }
    pub fn cpu(&self) -> Option<Change> {
        compare(&self.a.cpu_ms, &self.b.cpu_ms)
    }
    pub fn gpu(&self) -> Option<Change> {
        compare(&self.a.gpu_total(), &self.b.gpu_total())
    }
}

/// Everything one `abtest` run measured.
#[derive(Debug, Clone)]
pub struct AbReport {
    pub adapter: String,
    /// Nanoseconds per timestamp tick; `None` = no timestamp queries (GPU columns are null).
    pub period_ns: Option<f32>,
    pub size: (u32, u32),
    pub frames: usize,
    pub rounds: usize,
    pub cases: Vec<Case>,
}

impl AbReport {
    pub fn new(gpu: &Gpu, size: (u32, u32), frames: usize, rounds: usize) -> Self {
        Self {
            adapter: describe(&gpu.adapter.get_info()),
            period_ns: gpu.budget.timestamps.then(|| gpu.queue.get_timestamp_period()),
            size,
            frames,
            rounds,
            cases: Vec::new(),
        }
    }
}

fn ms(x: Option<f64>) -> String {
    x.map_or("null".into(), |v| format!("{v:.3}"))
}

impl fmt::Display for AbReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "adapter: {}", self.adapter)?;
        writeln!(
            f,
            "{}×{}, {} frames per side in {} alternating rounds; frame = wall time (Instant), median, 95 % bootstrap interval",
            self.size.0, self.size.1, self.frames, self.rounds
        )?;
        for c in &self.cases {
            let fr = c.frame();
            write!(
                f,
                "{:<24} {:<9} A {:>8} ms  B {:>8} ms  {}",
                c.scene,
                c.feature.name,
                ms(fr.map(|x| x.a_median)),
                ms(fr.map(|x| x.b_median)),
                fr.map_or("no samples".into(), |x| x.words())
            )?;
            if let Some(l) = &c.look {
                write!(f, "  · picture: mean |Δ| {:.2}, {:.1} ‰ changed", l.diff.mean_abs, l.diff.bad_permille())?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

/// The raw samples and the summary, for scripts and for diffing two runs.
pub fn json(r: &AbReport) -> serde_json::Value {
    use serde_json::json;
    let change = |c: Option<Change>| {
        c.map(|c| {
            json!({"a_median_ms": c.a_median, "b_median_ms": c.b_median, "ratio": c.ratio,
                   "ci95": [c.low, c.high], "verdict": format!("{:?}", c.verdict())})
        })
    };
    let run = |x: &Run| {
        json!({
            "frame_ms": x.frame_ms, "cpu_ms": x.cpu_ms,
            "gpu_ms": x.gpu.iter().map(|t| t.to_vec()).collect::<Vec<_>>(),
            "set_scene_ms": x.set_scene_ms, "first_frame_ms": x.first_frame_ms,
            "draw_calls": x.draw_calls, "culled": x.culled,
        })
    };
    json!({
        "tool": concat!("x3d-view abtest ", env!("CARGO_PKG_VERSION")),
        "adapter": r.adapter,
        "gpu_source": r.period_ns.map_or("null: no TIMESTAMP_QUERY on this device".to_string(),
            |p| format!("timestamp queries, {p} ns/tick")),
        "frame_source": "std::time::Instant around record + submit + wait",
        "passes": PASSES,
        "size": [r.size.0, r.size.1], "frames": r.frames, "rounds": r.rounds,
        "cases": r.cases.iter().map(|c| json!({
            "scene": c.scene, "feature": c.feature.name, "about": c.feature.about,
            "a": c.feature.a.label, "b": c.feature.b.label,
            "frame": change(c.frame()), "cpu": change(c.cpu()), "gpu": change(c.gpu()),
            "picture": c.look.as_ref().map(|l| json!({
                "mean_abs": l.diff.mean_abs, "max_abs": l.diff.max_abs,
                "changed_permille": l.diff.bad_permille(), "threshold": 2})),
            "samples": {"a": run(&c.a), "b": run(&c.b)},
        })).collect::<Vec<_>>(),
    })
}

/// A Chrome trace (open it in Perfetto or chrome://tracing): one process per case, one thread per
/// side, one slice per frame. GPU passes are nested under each frame laid end to end, because the
/// timestamps give each pass's length, not when it started relative to the frame.
pub fn trace(r: &AbReport) -> serde_json::Value {
    use serde_json::json;
    let mut events = Vec::new();
    for (pid, c) in r.cases.iter().enumerate() {
        events.push(json!({"ph": "M", "pid": pid, "name": "process_name",
            "args": {"name": format!("{} · {}", c.scene, c.feature.name)}}));
        for (tid, (side, run)) in [(&c.feature.a, &c.a), (&c.feature.b, &c.b)].into_iter().enumerate() {
            events.push(json!({"ph": "M", "pid": pid, "tid": tid, "name": "thread_name",
                "args": {"name": format!("{} {}", ["A", "B"][tid], side.label)}}));
            let mut t = 0.0;
            for (k, frame) in run.frame_ms.iter().enumerate() {
                events.push(json!({"ph": "X", "pid": pid, "tid": tid, "name": "frame", "ts": t * 1e3,
                    "dur": frame * 1e3, "args": {"cpu_ms": run.cpu_ms.get(k)}}));
                if let Some(times) = run.gpu.get(k) {
                    let mut s = t;
                    for (p, v) in times.iter().enumerate() {
                        if let Some(v) = v {
                            events.push(json!({"ph": "X", "pid": pid, "tid": tid, "name": PASSES[p],
                                "cat": "gpu", "ts": s * 1e3, "dur": v * 1e3}));
                            s += v;
                        }
                    }
                }
                t += frame;
            }
        }
    }
    json!({"traceEvents": events, "displayTimeUnit": "ms",
           "otherData": {"adapter": r.adapter, "note": "GPU pass slices are laid end to end inside each frame"}})
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n =
            (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                out.push(T[(n >> (18 - 6 * i)) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn img(png: &[u8], alt: &str) -> String {
    format!("<img alt=\"{}\" src=\"data:image/png;base64,{}\">", esc(alt), base64(png))
}

fn change_cell(c: Option<Change>) -> String {
    match c {
        None => "<td class=num>null</td><td>no samples</td>".into(),
        Some(c) => {
            let (class, word) = match c.verdict() {
                Verdict::Faster => ("faster", "▼ B faster"),
                Verdict::Slower => ("slower", "▲ B slower"),
                Verdict::Same => ("same", "● no clear change"),
            };
            format!(
                "<td class=num>{:+.1} %<br><small>{:+.1} to {:+.1}</small></td><td class={class}>{word}</td>",
                100.0 * c.ratio,
                100.0 * c.low,
                100.0 * c.high
            )
        }
    }
}

/// Frame time per frame, A and B, as an SVG line chart with a hover readout.
fn chart(id: usize, c: &Case) -> String {
    let (a, b) = (&c.a.frame_ms, &c.b.frame_ms);
    let n = a.len().max(b.len()).max(2);
    let top = a.iter().chain(b).fold(0.0f64, |m, &x| m.max(x)).max(1e-3) * 1.1;
    let (w, h, l, r, t, btm) = (640.0, 180.0, 44.0, 8.0, 8.0, 22.0);
    let x = |i: usize| l + (w - l - r) * i as f64 / (n - 1) as f64;
    let y = |v: f64| t + (h - t - btm) * (1.0 - v / top);
    let line = |v: &[f64], class: &str| {
        let pts: Vec<String> = v.iter().enumerate().map(|(i, &m)| format!("{:.1},{:.1}", x(i), y(m))).collect();
        format!("<polyline class=\"{class}\" points=\"{}\"/>", pts.join(" "))
    };
    let mut s = format!(
        "<figure class=chart><figcaption><span class=key-a>━ A</span> <span class=key-b>━ B</span> \
         frame time (ms) per frame, all rounds in order</figcaption>\
         <div class=plot><svg id=c{id} viewBox=\"0 0 {w} {h}\" role=img aria-label=\"frame times of A and B\" \
         data-a=\"{}\" data-b=\"{}\" data-x0=\"{l}\" data-x1=\"{}\">",
        a.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(","),
        b.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(","),
        w - r
    );
    for k in 0..=3 {
        let v = top * f64::from(k) / 3.0;
        let _ = write!(
            s,
            "<line class=grid x1=\"{l}\" x2=\"{}\" y1=\"{yy:.1}\" y2=\"{yy:.1}\"/><text class=tick x=\"{}\" y=\"{:.1}\">{v:.1}</text>",
            w - r,
            l - 6.0,
            y(v) + 4.0,
            yy = y(v)
        );
    }
    let _ = write!(s, "<text class=tick x=\"{l}\" y=\"{}\" style=\"text-anchor:start\">frame 1</text>", h - 6.0);
    let _ = write!(s, "<text class=tick x=\"{}\" y=\"{}\">{n}</text>", w - r, h - 6.0);
    s += &line(a, "a");
    s += &line(b, "b");
    s += "<line class=cross y1=\"0\" y2=\"180\" x1=\"-10\" x2=\"-10\"/></svg><div class=tip hidden></div></div></figure>";
    s
}

fn passes_table(c: &Case) -> String {
    let mut s = String::from(
        "<table><tr><th>pass</th><th class=num>A median ms</th><th class=num>B median ms</th><th class=num>Δ</th></tr>",
    );
    for (p, name) in PASSES.iter().enumerate() {
        let (a, b) = (median(&c.a.pass(p)), median(&c.b.pass(p)));
        if a.is_none() && b.is_none() {
            continue;
        }
        let d = match (a, b) {
            (Some(a), Some(b)) => format!("{:+.3}", b - a),
            _ => "only one side ran it".into(),
        };
        let _ = write!(
            s,
            "<tr><td>{name}</td><td class=num>{}</td><td class=num>{}</td><td class=num>{d}</td></tr>",
            ms(a),
            ms(b)
        );
    }
    let rows = [
        ("frame (wall)", median(&c.a.frame_ms), median(&c.b.frame_ms)),
        ("CPU record + submit", median(&c.a.cpu_ms), median(&c.b.cpu_ms)),
        ("set_scene, per round", median(&c.a.set_scene_ms), median(&c.b.set_scene_ms)),
        ("first frame (pipelines)", median(&c.a.first_frame_ms), median(&c.b.first_frame_ms)),
    ];
    for (name, a, b) in rows {
        let d = match (a, b) {
            (Some(a), Some(b)) => format!("{:+.3}", b - a),
            _ => String::new(),
        };
        let _ = write!(
            s,
            "<tr><td>{name}</td><td class=num>{}</td><td class=num>{}</td><td class=num>{d}</td></tr>",
            ms(a),
            ms(b)
        );
    }
    let _ = write!(
        s,
        "<tr><td>draw calls / CPU-culled (last frame)</td><td class=num>{} / {}</td><td class=num>{} / {}</td><td></td></tr></table>",
        c.a.draw_calls, c.a.culled, c.b.draw_calls, c.b.culled
    );
    s
}

const STYLE: &str = r#"
:root{color-scheme:light;--surface-1:#fff;--surface-2:#f6f6f6;--text-primary:#191919;--text-secondary:#666;
--line:#e2e2e2;--series-1:#257de0;--series-2:#f47230;--good:#008a17;--bad:#ec4647}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--surface-1:#191919;--surface-2:#222;
--text-primary:#efefef;--text-secondary:#9c9c9c;--line:#333;--series-1:#338ced;--series-2:#e76624;--good:#0aac23;--bad:#eb6263}}
body{font:14px/1.45 system-ui,sans-serif;background:var(--surface-1);color:var(--text-primary);margin:0 auto;max-width:1100px;padding:24px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 4px}p.meta,small,figcaption{color:var(--text-secondary)}
table{border-collapse:collapse;margin:8px 0 16px;width:100%}th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
th{font-weight:600;color:var(--text-secondary)}.num{text-align:right;font-variant-numeric:tabular-nums}
td.faster{color:var(--good)}td.slower{color:var(--bad)}td.same{color:var(--text-secondary)}
section{border-top:1px solid var(--line);margin-top:24px}.shots{display:flex;gap:8px;flex-wrap:wrap}
.shots figure{margin:0;flex:1 1 300px}.shots img{width:100%;image-rendering:auto;border:1px solid var(--line)}
.chart{margin:8px 0;max-width:760px}.plot{position:relative}svg{width:100%;height:auto;display:block}
polyline{fill:none;stroke-width:2;stroke-linejoin:round}polyline.a{stroke:var(--series-1)}polyline.b{stroke:var(--series-2)}
.key-a{color:var(--series-1)}.key-b{color:var(--series-2)}.grid{stroke:var(--line);stroke-width:1}
.tick{fill:var(--text-secondary);font-size:11px;text-anchor:end}.cross{stroke:var(--text-secondary);stroke-width:1}
.tip{position:absolute;top:0;pointer-events:none;background:var(--surface-2);border:1px solid var(--line);padding:4px 8px;border-radius:4px;font-size:12px;white-space:nowrap}
code{font-size:12px}
"#;

const SCRIPT: &str = r#"
for (const svg of document.querySelectorAll('svg[data-a]')) {
  const a = svg.dataset.a ? svg.dataset.a.split(',').map(Number) : [];
  const b = svg.dataset.b ? svg.dataset.b.split(',').map(Number) : [];
  const n = Math.max(a.length, b.length, 2), x0 = +svg.dataset.x0, x1 = +svg.dataset.x1;
  const cross = svg.querySelector('.cross'), tip = svg.parentElement.querySelector('.tip');
  svg.addEventListener('pointermove', e => {
    const r = svg.getBoundingClientRect(), vx = (e.clientX - r.left) * 640 / r.width;
    const i = Math.max(0, Math.min(n - 1, Math.round((vx - x0) / (x1 - x0) * (n - 1))));
    const cx = x0 + (x1 - x0) * i / (n - 1);
    cross.setAttribute('x1', cx); cross.setAttribute('x2', cx);
    const f = v => v === undefined ? '–' : v.toFixed(3) + ' ms';
    tip.textContent = `frame ${i + 1}   A ${f(a[i])}   B ${f(b[i])}`;
    tip.hidden = false;
    const px = cx * r.width / 640;
    tip.style.left = (px > r.width / 2 ? px - tip.offsetWidth - 8 : px + 8) + 'px';
  });
  svg.addEventListener('pointerleave', () => { tip.hidden = true; cross.setAttribute('x1', -10); cross.setAttribute('x2', -10); });
}
"#;

/// A self-contained HTML page: summary table, then per case the pictures, the frame-time chart
/// and the per-pass table.
pub fn html(r: &AbReport) -> String {
    let mut s = String::from("<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>x3d-view abtest</title>");
    let _ = write!(
        s,
        "<meta name=viewport content=\"width=device-width,initial-scale=1\"><style>{STYLE}</style></head><body>"
    );
    let _ = write!(
        s,
        "<h1>A/B test: what each renderer feature costs and changes</h1><p class=meta>{} · {}×{} · {} frames per side in {} alternating rounds · \
         GPU: {} · frame time: <code>Instant</code> around record, submit and wait · Δ is B against A at the medians, with a 95 % bootstrap interval; \
         changes inside ±1 % count as none · picture: a pixel counts as changed past 2 levels of 255.</p>",
        esc(&r.adapter),
        r.size.0,
        r.size.1,
        r.frames,
        r.rounds,
        r.period_ns
            .map_or("null (no timestamp queries on this device)".into(), |p| format!("timestamp queries, {p} ns/tick")),
    );
    s += "<table><tr><th>scene</th><th>feature</th><th class=num>A ms</th><th class=num>B ms</th><th class=num>frame Δ</th><th>verdict</th>\
          <th class=num>GPU Δ</th><th>GPU verdict</th><th class=num>picture changed</th></tr>";
    for (i, c) in r.cases.iter().enumerate() {
        let fr = c.frame();
        let pic = c.look.as_ref().map_or("not rendered".into(), |l| {
            format!("{:.1} ‰<br><small>mean |Δ| {:.2}</small>", l.diff.bad_permille(), l.diff.mean_abs)
        });
        let _ = write!(
            s,
            "<tr><td><a href=\"#case{i}\">{}</a></td><td>{}</td><td class=num>{}</td><td class=num>{}</td>{}{}<td class=num>{pic}</td></tr>",
            esc(&c.scene),
            esc(&c.feature.name),
            ms(fr.map(|x| x.a_median)),
            ms(fr.map(|x| x.b_median)),
            change_cell(fr),
            change_cell(c.gpu())
        );
    }
    s += "</table>";
    for (i, c) in r.cases.iter().enumerate() {
        let _ = write!(
            s,
            "<section id=case{i}><h2>{} · {}</h2><p class=meta>{}. A: <code>{}</code> · B: <code>{}</code></p>",
            esc(&c.scene),
            esc(&c.feature.name),
            esc(&c.feature.about),
            esc(&c.feature.a.label),
            esc(&c.feature.b.label)
        );
        if let Some(l) = &c.look {
            let _ = write!(
                s,
                "<div class=shots><figure>{}<figcaption>A</figcaption></figure><figure>{}<figcaption>B</figcaption></figure>\
                 <figure>{}<figcaption>where they differ: red by size, yellow past the threshold ({:.1} ‰ of pixels, largest {})</figcaption></figure></div>",
                img(&l.a_png, "side A"),
                img(&l.b_png, "side B"),
                img(&l.heat_png, "difference"),
                l.diff.bad_permille(),
                l.diff.max_abs
            );
        }
        s += &chart(i, c);
        s += &passes_table(c);
        s += "</section>";
    }
    let _ = write!(s, "<script>{SCRIPT}</script></body></html>");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_set_what_they_name() {
        let base = Shot::default();
        let s = patch(&base, "cull=gpu, shadows=on,msaa=1,tone_map=aces,ao=0.5").unwrap();
        assert_eq!((s.settings.cull, s.settings.shadows, s.msaa), (Cull::Gpu, true, 1));
        assert_eq!((s.settings.tone_map, s.settings.ao), (ToneMap::Aces, 0.5));
        assert!(patch(&base, "shadows=maybe").is_err());
        assert!(patch(&base, "msaa=2").is_err());
        assert!(patch(&base, "warp=9").is_err());
        for p in PRESETS {
            preset(p.0, &base).unwrap();
        }
        assert!(preset("nope", &base).is_err());
    }

    #[test]
    fn the_verdict_needs_the_whole_interval_past_noise() {
        let a: Vec<f64> = (0..200).map(|i| 10.0 + f64::from(i % 7) * 0.01).collect();
        let slower: Vec<f64> = a.iter().map(|x| x * 1.2).collect();
        let c = compare(&a, &slower).unwrap();
        assert_eq!(c.verdict(), Verdict::Slower);
        assert!((c.ratio - 0.2).abs() < 1e-9 && c.low > 0.15 && c.high < 0.25);
        assert_eq!(compare(&slower, &a).unwrap().verdict(), Verdict::Faster);
        let same: Vec<f64> = a.iter().rev().copied().collect();
        assert_eq!(compare(&a, &same).unwrap().verdict(), Verdict::Same);
        assert!(compare(&[], &a).is_none());
    }

    #[test]
    fn base64_matches_the_rfc_examples() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn a_shrunk_heat_map_keeps_a_lone_changed_pixel() {
        let mut heat = RgbaImage::from_pixel(1920, 1080, image::Rgba([0, 0, 0, 255]));
        heat.put_pixel(1001, 501, image::Rgba([255, 255, 0, 255]));
        let small = max_pool(&heat);
        assert!(small.width() <= THUMB);
        assert!(small.pixels().any(|p| p[1] == 255));
    }
}
