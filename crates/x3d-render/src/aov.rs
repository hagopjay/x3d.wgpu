//! AOVs for vision datasets: one camera, four aligned images and a camera sidecar.
//!
//! `render()` draws the scene four times from one camera at MSAA 1: the lit picture, then three data
//! views (`DebugView::is_data`: cleared to 0, no sky, glow, rendered textures or post):
//!
//! | AOV | view | per pixel |
//! |---|---|---|
//! | `rgb` | `Lit` | the picture, as `render` would draw it without MSAA |
//! | `instance` | `ObjectId` | instance + 1 of the front-most opaque surface, 0 = nothing: one instance per drawn Shape (a USE is its own instance) and per splat cloud; `labels.json` maps each to its semantic label (nearest DEF, node type, PROTO), the grouping `perceive` reports |
//! | `depth` | `DepthMetric` | planar depth in metres along the view axis (not along the ray), 0 = nothing; 24-bit fixed point of depth / far, so the step is far / 16,777,215 |
//! | `normal` | `NormalPacked` | world-space shading normal (faces the camera; normal maps applied), octahedral 12 + 12 bits, under 0.07 degrees |
//!
//! The camera sidecar (`CameraModel`) is what a vision pipeline needs to use the depth: pinhole
//! intrinsics in pixels with the X3D `fieldOfView` on the *smaller* image side, and the world-to-camera
//! matrix in both the OpenGL / X3D convention (camera looks down −Z, +Y up) and the OpenCV one (looks
//! down +Z, +Y down). The two traps the Marble→Atlas fold-back recorded are fixed by name here:
//! `depth_kind: "planar"` and `fov_side`. The witness is `tests/aov.rs`: CPU rays built from this
//! sidecar alone, never from the renderer's matrices.
//!
//! Splats are in `instance` (where at least half opaque) but not in `depth` or `normal`: a Gaussian has no
//! single surface. Lines, points and glow are in none of the data AOVs, and a surface under half opaque
//! (glass) is see-through in all three, as in `perceive`. Orthographic cameras are refused.

use std::path::Path;

use anyhow::{Context, Result, bail};
use glam::{Mat4, Vec2, Vec3};
use image::RgbaImage;
use x3d_scene::Scene;

use crate::Gpu;
use crate::camera::OrbitCamera;
use crate::headless::Offscreen;
use crate::renderer::{DebugView, RenderSettings, Renderer, ToneMap};

/// Largest 24-bit code.
const Q24: f32 = 16_777_215.0;

/// A pinhole camera, as the AOVs were rendered.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraModel {
    pub width: u32,
    pub height: u32,
    /// Focal lengths in pixels (equal: square pixels).
    pub fx: f64,
    pub fy: f64,
    /// Principal point in pixels; pixel (i, j) has its centre at (i + 0.5, j + 0.5), y down.
    pub cx: f64,
    pub cy: f64,
    /// X3D `fieldOfView` (radians) and the image side it spans: "height" when width >= height, else "width".
    pub field_of_view: f64,
    pub fov_side: &'static str,
    pub near: f64,
    pub far: f64,
    pub eye: [f64; 3],
    /// World to camera, OpenGL / X3D convention (column-major rows as written: `m[col][row]`).
    pub world_to_camera_gl: [[f32; 4]; 4],
}

impl CameraModel {
    pub fn from_camera(cam: &OrbitCamera, size: (u32, u32)) -> Result<Self> {
        if cam.ortho.is_some() {
            bail!("AOVs need a perspective camera: OrthoViewpoint is refused, not approximated");
        }
        let (w, h) = (f64::from(size.0), f64::from(size.1));
        let fov = f64::from(cam.field_of_view);
        // X3D 19.4.2: fieldOfView is the smaller of the two angles; OrbitCamera::fov_y applies the same rule.
        let (fov_side, f) =
            if w >= h { ("height", h / 2.0 / (fov / 2.0).tan()) } else { ("width", w / 2.0 / (fov / 2.0).tan()) };
        let (near, far) = cam.near_far();
        Ok(Self {
            width: size.0,
            height: size.1,
            fx: f,
            fy: f,
            cx: w / 2.0,
            cy: h / 2.0,
            field_of_view: fov,
            fov_side,
            near: f64::from(near),
            far: f64::from(far),
            eye: cam.eye().as_dvec3().to_array(),
            world_to_camera_gl: cam.view().to_cols_array_2d(),
        })
    }

    /// The intrinsic matrix K (row-major), OpenCV convention.
    pub fn k(&self) -> [[f64; 3]; 3] {
        [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]]
    }

    /// World to camera in the OpenCV convention (x right, y down, z forward): diag(1, −1, −1) · GL.
    pub fn world_to_camera_cv(&self) -> [[f32; 4]; 4] {
        let flip = Mat4::from_diagonal(glam::Vec4::new(1.0, -1.0, -1.0, 1.0));
        (flip * Mat4::from_cols_array_2d(&self.world_to_camera_gl)).to_cols_array_2d()
    }

    /// The world point a pixel's planar depth puts it at: (u, v) in pixels (centre of pixel i is i + 0.5).
    pub fn unproject(&self, u: f64, v: f64, depth: f64) -> Vec3 {
        let xc = (u - self.cx) / self.fx * depth;
        let yc = (v - self.cy) / self.fy * depth;
        let cv = glam::DVec3::new(xc, yc, depth);
        let to_world = Mat4::from_cols_array_2d(&self.world_to_camera_cv()).inverse().as_dmat4();
        to_world.transform_point3(cv).as_vec3()
    }

    pub fn to_json(&self) -> serde_json::Value {
        let cv = self.world_to_camera_cv();
        let rows = |m: [[f32; 4]; 4]| -> Vec<Vec<f32>> { (0..4).map(|r| (0..4).map(|c| m[c][r]).collect()).collect() };
        serde_json::json!({
            "schema": "x3d.wgpu.aov-camera/1",
            "model": "pinhole",
            "width": self.width, "height": self.height,
            "K": self.k(), "fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
            "pixel_centre": "pixel (i, j) is centred at (i + 0.5, j + 0.5), j down",
            "field_of_view": self.field_of_view, "fov_side": self.fov_side,
            "near": self.near, "far": self.far, "eye": self.eye,
            "depth_kind": "planar",
            "depth_note": "metres along the camera's view axis (z in the OpenCV frame), not the distance along the ray",
            "world_to_camera_opencv": rows(cv),
            "world_to_camera_opengl": rows(self.world_to_camera_gl),
            "frames": "opencv: x right, y down, z forward; opengl / X3D: x right, y up, looks down -z",
        })
    }
}

/// The four images, aligned pixel for pixel, row-major, y down.
#[derive(Debug)]
pub struct Aovs {
    pub size: (u32, u32),
    pub rgb: RgbaImage,
    /// Instance + 1 per pixel; 0 = nothing.
    pub instance: Vec<u32>,
    /// What each instance is (index = instance).
    pub instances: Vec<Instance>,
    /// Planar depth in metres; 0 = nothing.
    pub depth: Vec<f32>,
    /// Unit world-space normal; zero where `depth` is 0.
    pub normal: Vec<Vec3>,
    pub camera: CameraModel,
}

fn data_settings(view: DebugView) -> RenderSettings {
    RenderSettings { view, tone_map: ToneMap::Off, bloom: 0.0, shadows: false, ..Default::default() }
}

fn rgb24(p: &image::Rgba<u8>) -> u32 {
    u32::from(p[0]) | (u32::from(p[1]) << 8) | (u32::from(p[2]) << 16)
}

/// Decode one `DepthMetric` pixel to metres (0 = nothing).
pub fn decode_depth(code: u32, far: f64) -> f32 {
    if code == 0 { 0.0 } else { (f64::from(code) / f64::from(Q24) * far) as f32 }
}

/// Decode one `NormalPacked` pixel to a unit vector.
pub fn decode_normal(code: u32) -> Vec3 {
    let e = Vec2::new((code & 4095) as f32, ((code >> 12) & 4095) as f32) / 4095.0 * 2.0 - Vec2::ONE;
    let mut n = Vec3::new(e.x, e.y, 1.0 - e.x.abs() - e.y.abs());
    if n.z < 0.0 {
        let (x, y) = (n.x, n.y);
        n.x = (1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 };
        n.y = (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 };
    }
    n.normalize()
}

fn draw(
    gpu: &Gpu,
    r: &mut Renderer,
    camera: &OrbitCamera,
    size: (u32, u32),
    settings: &RenderSettings,
) -> Result<RgbaImage> {
    let target = Offscreen::new(&gpu.device, size, r.color_format());
    r.render(&target.view, size, camera, settings);
    target.read(gpu).map_err(|e| anyhow::anyhow!("read back {:?}: {e:?}", settings.view))
}

/// One instance per draw and per splat cloud: the scene with every draw's label replaced by its own
/// index, and `Instance`s that say which semantic label each came from.
#[derive(Debug, Clone, PartialEq)]
pub struct Instance {
    /// What it is: index into the original `Scene::labels`.
    pub label: u32,
    /// "draw" or "splats", and its index in `Scene::draws` / `Scene::splats`.
    pub source: (&'static str, usize),
}

pub fn instance_scene(scene: &Scene) -> (Scene, Vec<Instance>) {
    let mut s = scene.clone();
    let mut out = Vec::with_capacity(s.draws.len() + s.splats.len());
    for (i, d) in s.draws.iter_mut().enumerate() {
        out.push(Instance { label: d.label, source: ("draw", i) });
        d.label = i as u32;
    }
    let n = s.draws.len() as u32;
    for (i, c) in s.splats.iter_mut().enumerate() {
        out.push(Instance { label: c.label, source: ("splats", i) });
        c.label = n + i as u32;
    }
    (s, out)
}

/// Render the four AOVs. The renderer must have been made with MSAA 1 and an `Rgba8Unorm` target, and
/// `set_scene` with `scene` (as for `perception::label_image`); it is left set to `scene` again.
pub fn render(gpu: &Gpu, r: &mut Renderer, scene: &Scene, camera: &OrbitCamera, size: (u32, u32)) -> Result<Aovs> {
    let model = CameraModel::from_camera(camera, size)?;
    let rgb = draw(gpu, r, camera, size, &RenderSettings::default())?;
    let (by_instance, instances) = instance_scene(scene);
    r.set_scene(&by_instance);
    let ids = draw(gpu, r, camera, size, &data_settings(DebugView::ObjectId));
    r.set_scene(scene);
    let ids = ids?;
    let dep = draw(gpu, r, camera, size, &data_settings(DebugView::DepthMetric))?;
    let nor = draw(gpu, r, camera, size, &data_settings(DebugView::NormalPacked))?;
    let depth: Vec<f32> = dep.pixels().map(|p| decode_depth(rgb24(p), model.far)).collect();
    let normal =
        nor.pixels().zip(&depth).map(|(p, &d)| if d > 0.0 { decode_normal(rgb24(p)) } else { Vec3::ZERO }).collect();
    Ok(Aovs { size, rgb, instance: ids.pixels().map(rgb24).collect(), instances, depth, normal, camera: model })
}

/// Write a portable float map (PFM: little-endian, rows bottom to top as the format requires).
fn write_pfm(path: &Path, size: (u32, u32), channels: usize, value: impl Fn(usize) -> [f32; 3]) -> Result<()> {
    let (w, h) = (size.0 as usize, size.1 as usize);
    let mut out = format!("{}\n{} {}\n-1.0\n", if channels == 3 { "PF" } else { "Pf" }, w, h).into_bytes();
    for y in (0..h).rev() {
        for x in 0..w {
            let v = value(y * w + x);
            for c in v.iter().take(channels) {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}

/// Write the AOVs as files a dataset loader reads: `rgb.png`, `instance.png` (label + 1 as 24-bit RGB),
/// `depth.pfm` (metres), `normal.pfm` (world-space), `camera.json`, `labels.json`, `manifest.json` (sha256
/// of each file). Returns the manifest.
pub fn write(dir: &Path, aovs: &Aovs, scene: &Scene, source: &str) -> Result<serde_json::Value> {
    use sha2::Digest;
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let (w, h) = aovs.size;
    aovs.rgb.save(dir.join("rgb.png"))?;
    let mut inst = image::RgbImage::new(w, h);
    for (i, p) in inst.pixels_mut().enumerate() {
        let v = aovs.instance[i];
        *p = image::Rgb([(v & 255) as u8, ((v >> 8) & 255) as u8, ((v >> 16) & 255) as u8]);
    }
    inst.save(dir.join("instance.png"))?;
    write_pfm(&dir.join("depth.pfm"), aovs.size, 1, |i| [aovs.depth[i], 0.0, 0.0])?;
    write_pfm(&dir.join("normal.pfm"), aovs.size, 3, |i| aovs.normal[i].to_array())?;
    std::fs::write(dir.join("camera.json"), serde_json::to_string_pretty(&aovs.camera.to_json())?)?;
    let mut counts = std::collections::BTreeMap::<u32, u32>::new();
    for &v in &aovs.instance {
        if v > 0 {
            *counts.entry(v).or_default() += 1;
        }
    }
    let labels: Vec<serde_json::Value> = counts
        .iter()
        .filter_map(|(&v, &px)| {
            let inst = aovs.instances.get(v as usize - 1)?;
            let l = scene.labels.get(inst.label as usize)?;
            Some(serde_json::json!({"id": v, "source": inst.source.0, "index": inst.source.1,
                "semantic": inst.label, "def": l.def, "kind": l.kind, "pixels": px,
                "proto": l.instance.as_ref().map(|(i, p, t)| serde_json::json!({"name": i, "proto": p, "traits": t}))}))
        })
        .collect();
    std::fs::write(
        dir.join("labels.json"),
        serde_json::to_string_pretty(&serde_json::json!({
        "schema": "x3d.wgpu.aov-labels/1", "id_rule": "instance.png pixel = R + 256 G + 65536 B = instance + 1; 0 = nothing. One instance per drawn Shape (a USE is its own) and per splat cloud; `semantic` groups them by nearest DEF, node type and PROTO, as perceive does",
        "labels": labels }))?,
    )?;
    let mut files = serde_json::Map::new();
    for f in ["rgb.png", "instance.png", "depth.pfm", "normal.pfm", "camera.json", "labels.json"] {
        let bytes = std::fs::read(dir.join(f))?;
        files.insert(f.into(), serde_json::json!(format!("{:x}", sha2::Sha256::digest(&bytes))));
    }
    let covered = aovs.depth.iter().filter(|&&d| d > 0.0).count();
    let semantic: std::collections::BTreeSet<u32> =
        counts.keys().filter_map(|&v| aovs.instances.get(v as usize - 1).map(|i| i.label)).collect();
    let manifest = serde_json::json!({
        "schema": "x3d.wgpu.aov/1", "source": source, "size": [w, h], "files": files,
        "covered_pixels": covered, "visible_instances": counts.len(), "visible_labels": semantic.len(),
        "depth_step_m": aovs.camera.far / f64::from(Q24), "normal_step_deg": 0.07,
        "engine": "x3d.wgpu aov (Lit, ObjectId, DepthMetric, NormalPacked; MSAA 1)",
        "limits": ["splats are in instance only", "lines, points and glow are in no data AOV",
            "surfaces under half opaque are see-through in the data AOVs", "orthographic cameras refused"],
    });
    std::fs::write(dir.join("manifest.json"), serde_json::to_string_pretty(&manifest)?)?;
    Ok(manifest)
}
