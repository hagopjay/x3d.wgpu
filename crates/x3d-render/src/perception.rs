//! S7 perception: "what can I see from here?" as data, for agents (the x3d_mcp `perceive` tool).
//!
//! `perceive()` renders the scene once in the `DebugView::ObjectId` view (each pixel holds the label of
//! the front-most thing there: a Shape, or a GaussianSplats cloud where at least half opaque) and counts
//! pixels per label. A label is the nearest DEF above the drawn node plus the PROTO instance it belongs
//! to and the traits that PROTO claims (`x3d_scene::scene::Label`, from expansion's instance map).
//! So the answer reads like "Flock B (Flock, x3d:Activatable/1): 4,100 px, 3.2 % of the view".
//!
//! Glow (particles, additive splats), lines and points are not counted: they are not opaque surfaces.
//! The witness that this agrees with geometry is `tests/perception.rs` (CPU ray casting over random
//! viewpoints) with a control that must fail (an occluder left out of the ID pass).

use x3d_scene::Scene;

use crate::Gpu;
use crate::camera::OrbitCamera;
use crate::headless::Offscreen;
use crate::renderer::{DebugView, RenderSettings, Renderer, ToneMap};

/// One visible thing.
#[derive(Debug, Clone, PartialEq)]
pub struct Seen {
    /// Index into `Scene::labels`.
    pub label: u32,
    pub def: String,
    pub kind: String,
    /// (instance, PROTO name, traits), when it is part of a PROTO instance.
    pub instance: Option<(String, String, Vec<String>)>,
    pub pixels: u32,
    /// Share of the whole view, 0..1.
    pub share: f32,
    /// Pixel bounding box: x0, y0, x1, y1 (inclusive), y down.
    pub bbox: [u32; 4],
    /// Pixel centroid, y down.
    pub centroid: [f32; 2],
}

/// The settings perception renders with: labels, no tone mapping, bloom or shadows.
pub fn settings() -> RenderSettings {
    RenderSettings {
        view: DebugView::ObjectId,
        tone_map: ToneMap::Off,
        bloom: 0.0,
        shadows: false,
        ..Default::default()
    }
}

/// Render the label image (`width × height` label indices + 1; 0 = nothing). The renderer must have been
/// made with MSAA 1 and an `Rgba8Unorm` target, and `set_scene` with this scene.
pub fn label_image(gpu: &Gpu, r: &mut Renderer, camera: &OrbitCamera, size: (u32, u32)) -> Vec<u32> {
    let target = Offscreen::new(&gpu.device, size, r.color_format());
    r.render(&target.view, size, camera, &settings());
    let img = target.read(gpu).expect("read back the ObjectId view");
    img.pixels().map(|p| u32::from(p[0]) | (u32::from(p[1]) << 8) | (u32::from(p[2]) << 16)).collect()
}

/// What is visible from `camera`, largest first.
pub fn perceive(gpu: &Gpu, r: &mut Renderer, scene: &Scene, camera: &OrbitCamera, size: (u32, u32)) -> Vec<Seen> {
    summarise(scene, &label_image(gpu, r, camera, size), size)
}

/// Count a label image into `Seen`s (labels that are not in the scene are ignored).
pub fn summarise(scene: &Scene, ids: &[u32], size: (u32, u32)) -> Vec<Seen> {
    let mut acc: std::collections::BTreeMap<u32, (u32, [u32; 4], [f64; 2])> = Default::default();
    for (i, &id) in ids.iter().enumerate() {
        if id == 0 || id as usize > scene.labels.len() {
            continue;
        }
        let (x, y) = (i as u32 % size.0, i as u32 / size.0);
        let e = acc.entry(id - 1).or_insert((0, [x, y, x, y], [0.0; 2]));
        e.0 += 1;
        e.1 = [e.1[0].min(x), e.1[1].min(y), e.1[2].max(x), e.1[3].max(y)];
        e.2[0] += f64::from(x);
        e.2[1] += f64::from(y);
    }
    let total = (size.0 * size.1).max(1) as f32;
    let mut out: Vec<Seen> = acc
        .into_iter()
        .map(|(label, (pixels, bbox, sum))| {
            let l = &scene.labels[label as usize];
            Seen {
                label,
                def: l.def.clone(),
                kind: l.kind.clone(),
                instance: l.instance.clone(),
                pixels,
                share: pixels as f32 / total,
                bbox,
                centroid: [(sum[0] / f64::from(pixels)) as f32, (sum[1] / f64::from(pixels)) as f32],
            }
        })
        .collect();
    out.sort_by(|a, b| b.pixels.cmp(&a.pixels).then(a.label.cmp(&b.label)));
    out
}

/// One line per seen thing, for people and agents.
pub fn describe(seen: &[Seen]) -> String {
    let mut s = String::new();
    for v in seen {
        let name = if v.def.is_empty() { format!("<{}>", v.kind) } else { v.def.clone() };
        let inst = v.instance.as_ref().map_or(String::new(), |(i, p, t)| {
            if t.is_empty() { format!(" in {i} ({p})") } else { format!(" in {i} ({p}, {})", t.join(" ")) }
        });
        s.push_str(&format!("{name}{inst}: {} px, {:.1} % of the view, box {:?}\n", v.pixels, 100.0 * v.share, v.bbox));
    }
    s
}
