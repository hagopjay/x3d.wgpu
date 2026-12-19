//! AOV witness. `aov::render()` reads three GPU data views; the witness never touches the renderer's
//! matrices. It builds each sample's ray from the camera sidecar alone (K and the OpenCV world-to-camera
//! matrix, as a vision pipeline would), intersects the scene's own triangles on the CPU (Möller–Trumbore),
//! and compares, per sample pixel:
//!   instance: the label of the first triangle hit;
//!   depth:    the hit point's planar depth (z in the OpenCV camera frame);
//!   normal:   the hit triangle's normal, turned to face the camera;
//!   unproject(u, v, depth) lands on the hit point.
//! Over random viewpoints, landscape and portrait (portrait puts `fieldOfView` on the width).
//! Controls (must fail): reading the depth as distance along the ray, putting the field of view on the
//! wrong side, and the OpenGL matrix used as if it were OpenCV (y not flipped).

use glam::{Mat4, Vec3};
use x3d_render::aov::{self, Aovs, CameraModel};
use x3d_render::camera::OrbitCamera;
use x3d_render::headless::camera_for;
use x3d_render::{Gpu, Renderer};
use x3d_scene::Scene;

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

const SCENE: &str = r#"<X3D version='4.0'><Scene>
<Transform DEF='Ground' translation='0 -0.5 0'><Shape><Appearance><Material/></Appearance><Box size='14 0.2 14'/></Shape></Transform>
<Transform DEF='Wall' translation='0 1 1.5' rotation='0 1 0 0.4'><Shape><Appearance><Material/></Appearance><Box size='4 3 0.3'/></Shape></Transform>
<Transform DEF='Ball' translation='0 0.6 -0.5'><Shape><Appearance><Material diffuseColor='1 0 0'/></Appearance><Sphere radius='0.7'/></Shape></Transform>
<Transform DEF='Cone' translation='-3.5 0.5 -1'><Shape><Appearance><Material diffuseColor='0 1 0'/></Appearance><Cone bottomRadius='0.8' height='2'/></Shape></Transform>
<Transform DEF='Can' translation='3.5 0.5 -1.5' rotation='1 0 0 0.3'><Shape><Appearance><Material diffuseColor='0 0 1'/></Appearance><Cylinder radius='0.6' height='2'/></Shape></Transform>
</Scene></X3D>"#;

fn load() -> Scene {
    let opts = x3d_scene::LoadOptions { segments: 16, ..Default::default() };
    let mut s = x3d_scene::parse_str_with(SCENE, &opts).expect("parse");
    s.advance(0.0);
    s
}

fn triangles(scene: &Scene) -> Vec<([Vec3; 3], u32)> {
    let mut out = Vec::new();
    for (k, d) in scene.draws.iter().enumerate() {
        if d.mesh.topology != x3d_scene::scene::Topology::Triangles {
            continue;
        }
        let p = |i: u32| d.transform.transform_point3(Vec3::from(d.mesh.vertices[i as usize].position));
        for t in d.mesh.indices.chunks_exact(3) {
            // instance = draw index + 1 (aov::instance_scene)
            out.push(([p(t[0]), p(t[1]), p(t[2])], k as u32 + 1));
        }
    }
    out
}

fn hit(o: Vec3, d: Vec3, t: &[Vec3; 3]) -> Option<f32> {
    let (e1, e2) = (t[1] - t[0], t[2] - t[0]);
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-9 {
        return None;
    }
    let s = o - t[0];
    let u = s.dot(p) / det;
    let q = s.cross(e1);
    let v = d.dot(q) / det;
    let w = e2.dot(q) / det;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && w > 1e-4).then_some(w)
}

/// How a pipeline reads the sidecar. `Honest` is the documented reading; the others are planted faults.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Reading {
    Honest,
    RayDepth,
    FovOtherSide,
    GlAsCv,
}

/// The sidecar's ray through pixel centre (x + 0.5, y + 0.5), and the matrix it read.
fn ray(m: &CameraModel, x: u32, y: u32, reading: Reading) -> (Vec3, Vec3, Mat4) {
    let (mut fx, mut fy) = (m.fx, m.fy);
    if reading == Reading::FovOtherSide {
        // the classic slip: fieldOfView taken as the vertical angle whatever the aspect
        let f = f64::from(m.height) / 2.0 / (m.field_of_view / 2.0).tan();
        (fx, fy) = (f, f);
    }
    let w2c = if reading == Reading::GlAsCv { m.world_to_camera_gl } else { m.world_to_camera_cv() };
    let w2c = Mat4::from_cols_array_2d(&w2c);
    let c2w = w2c.inverse();
    let dc = Vec3::new(((f64::from(x) + 0.5 - m.cx) / fx) as f32, ((f64::from(y) + 0.5 - m.cy) / fy) as f32, 1.0);
    let o = c2w.transform_point3(Vec3::ZERO);
    let d = (c2w.transform_point3(dc) - o).normalize();
    (o, d, w2c)
}

struct Tally {
    samples: usize,
    id_bad: usize,
    depth_bad: usize,
    normal_bad: usize,
    unproject_bad: usize,
    worst_depth: f32,
    worst_normal_deg: f32,
}

fn compare(a: &Aovs, tris: &[([Vec3; 3], u32)], reading: Reading, t: &mut Tally) {
    let (w, h) = a.size;
    let m = &a.camera;
    let step = (m.far / 16_777_215.0) as f32;
    for j in (2..h).step_by(5) {
        for i in (2..w).step_by(5) {
            let (o, d, w2c) = ray(m, i, j, reading);
            let mut best: Option<(f32, usize)> = None;
            for (k, (tri, _)) in tris.iter().enumerate() {
                if let Some(s) = hit(o, d, tri)
                    && best.is_none_or(|b| s < b.0)
                {
                    best = Some((s, k));
                }
            }
            let px = (j * w + i) as usize;
            let got_id = a.instance[px];
            let Some((s, k)) = best else {
                t.samples += 1;
                t.id_bad += usize::from(got_id != 0);
                continue;
            };
            t.samples += 1;
            let (tri, label) = tris[k];
            if got_id != label {
                t.id_bad += 1;
                continue; // a different surface: depth and normal are not comparable
            }
            let p = o + d * s;
            let planar = w2c.transform_point3(p).z.abs();
            let want = if reading == Reading::RayDepth { s } else { planar };
            let got = a.depth[px];
            let err = (got - want).abs();
            t.worst_depth = t.worst_depth.max(err);
            if err > 2.0 * step + 2e-4 * want {
                t.depth_bad += 1;
            }
            let mut n = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize();
            if n.dot(d) > 0.0 {
                n = -n;
            }
            let ang = a.normal[px].dot(n).clamp(-1.0, 1.0).acos().to_degrees();
            // smooth-shaded curved surfaces interpolate vertex normals: allow the facet spread
            if ang > 12.0 {
                t.normal_bad += 1;
            }
            t.worst_normal_deg = t.worst_normal_deg.max(ang.min(180.0));
            let back = m.unproject(f64::from(i) + 0.5, f64::from(j) + 0.5, f64::from(got));
            if (back - p).length() > 2.0 * step + 2e-4 * planar {
                t.unproject_bad += 1;
            }
        }
    }
}

fn views(scene: &Scene, n: usize) -> Vec<OrbitCamera> {
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut f = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    (0..n)
        .map(|_| {
            let mut c = camera_for(scene, None);
            c.target = Vec3::new(f() * 2.0 - 1.0, 0.5 * f(), f() * 2.0 - 1.0);
            c.distance = 6.0 + 8.0 * f();
            c.yaw = std::f32::consts::TAU * f();
            c.pitch = 0.05 + 0.9 * f();
            c.field_of_view = 0.6 + 0.6 * f();
            c
        })
        .collect()
}

fn run(gpu: &Gpu, scene: &Scene, cams: &[OrbitCamera], size: (u32, u32), reading: Reading) -> Tally {
    let mut r = Renderer::new(gpu, wgpu::TextureFormat::Rgba8Unorm, 1);
    r.set_scene(scene);
    let tris = triangles(scene);
    let mut t = Tally {
        samples: 0,
        id_bad: 0,
        depth_bad: 0,
        normal_bad: 0,
        unproject_bad: 0,
        worst_depth: 0.0,
        worst_normal_deg: 0.0,
    };
    for cam in cams {
        let a = aov::render(gpu, &mut r, scene, cam, size).expect("aovs");
        compare(&a, &tris, reading, &mut t);
    }
    t
}

fn rate(bad: usize, all: usize) -> f64 {
    bad as f64 / all.max(1) as f64
}

#[test]
fn aovs_agree_with_rays_built_from_the_sidecar_alone() {
    let Some(gpu) = gpu() else { return };
    let scene = load();
    let cams = views(&scene, 12);
    for size in [(120u32, 80u32), (80u32, 120u32)] {
        let t = run(&gpu, &scene, &cams, size, Reading::Honest);
        eprintln!(
            "{size:?}: {} samples; instance {} / depth {} / normal {} / unproject {} differ; worst depth error {:.2e} m, worst normal {:.2} deg",
            t.samples, t.id_bad, t.depth_bad, t.normal_bad, t.unproject_bad, t.worst_depth, t.worst_normal_deg
        );
        assert!(t.samples > 2000, "too few samples: {}", t.samples);
        assert!(rate(t.id_bad, t.samples) < 0.01, "instance disagrees on {:.2} %", 100.0 * rate(t.id_bad, t.samples));
        assert!(rate(t.depth_bad, t.samples) < 0.005, "depth disagrees on {} samples", t.depth_bad);
        assert!(rate(t.normal_bad, t.samples) < 0.01, "normal disagrees on {} samples", t.normal_bad);
        assert!(rate(t.unproject_bad, t.samples) < 0.005, "unproject misses on {} samples", t.unproject_bad);
    }
}

#[test]
fn planted_misreadings_of_the_sidecar_are_caught() {
    let Some(gpu) = gpu() else { return };
    let scene = load();
    let cams = views(&scene, 6);
    let honest = run(&gpu, &scene, &cams, (80, 120), Reading::Honest);
    let base = rate(honest.id_bad + honest.depth_bad, honest.samples).max(1e-4);
    for reading in [Reading::RayDepth, Reading::FovOtherSide, Reading::GlAsCv] {
        let t = run(&gpu, &scene, &cams, (80, 120), reading);
        let r = rate(t.id_bad + t.depth_bad, t.samples);
        eprintln!("control {reading:?}: {:.1} % of samples wrong (honest {:.2} %)", 100.0 * r, 100.0 * base);
        assert!(r > 10.0 * base && r > 0.05, "{reading:?} was not caught: {:.2} %", 100.0 * r);
    }
}

#[test]
fn the_files_round_trip() {
    let Some(gpu) = gpu() else { return };
    let scene = load();
    let mut r = Renderer::new(&gpu, wgpu::TextureFormat::Rgba8Unorm, 1);
    r.set_scene(&scene);
    let cam = views(&scene, 1).remove(0);
    let a = aov::render(&gpu, &mut r, &scene, &cam, (64, 48)).expect("aovs");
    let dir = std::env::temp_dir().join(format!("x3d-aov-{}", std::process::id()));
    let manifest = aov::write(&dir, &a, &scene, "test").expect("write");
    // depth.pfm: header, then little-endian f32 rows bottom to top
    let bytes = std::fs::read(dir.join("depth.pfm")).unwrap();
    let head = b"Pf\n64 48\n-1.0\n";
    assert_eq!(&bytes[..head.len()], head);
    let body = &bytes[head.len()..];
    assert_eq!(body.len(), 64 * 48 * 4);
    let at = |x: usize, y: usize| {
        let i = ((47 - y) * 64 + x) * 4;
        f32::from_le_bytes(body[i..i + 4].try_into().unwrap())
    };
    for (x, y) in [(5, 5), (32, 24), (60, 40)] {
        assert_eq!(at(x, y), a.depth[y * 64 + x]);
    }
    let cam_json: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("camera.json")).unwrap()).unwrap();
    assert_eq!(cam_json["depth_kind"], "planar");
    assert_eq!(cam_json["fov_side"], "height");
    let labels: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("labels.json")).unwrap()).unwrap();
    assert!(labels["labels"].as_array().unwrap().iter().any(|l| l["def"] == "Ground"));
    assert_eq!(manifest["files"].as_object().unwrap().len(), 6);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn shapes_without_a_def_are_separate_instances_of_one_label() {
    let opts = x3d_scene::LoadOptions { segments: 12, ..Default::default() };
    let mut scene = x3d_scene::parse_str_with(
        "<X3D version='4.0'><Scene><Transform translation='-1 0 0'><Shape><Box/></Shape></Transform>\
         <Transform translation='1 0 0'><Shape><Box/></Shape></Transform></Scene></X3D>",
        &opts,
    )
    .unwrap();
    scene.advance(0.0);
    assert_eq!(scene.draws[0].label, scene.draws[1].label, "perceive groups them: same (no) DEF");
    let (s, inst) = aov::instance_scene(&scene);
    assert_eq!((s.draws[0].label, s.draws[1].label), (0, 1));
    assert_eq!(inst[0].label, inst[1].label);
}

#[test]
fn an_orthographic_camera_is_refused() {
    let scene = load();
    let mut cam = camera_for(&scene, None);
    cam.ortho = Some([-1.0, -1.0, 1.0, 1.0]);
    assert!(CameraModel::from_camera(&cam, (8, 8)).is_err());
}

#[test]
fn octahedral_codes_round_trip_within_the_stated_step() {
    let mut worst: f32 = 0.0;
    for k in 0..2000u32 {
        let a = k as f32 * 0.618_034 * std::f32::consts::TAU;
        let z = 1.0 - 2.0 * (k as f32 + 0.5) / 2000.0;
        let n = Vec3::new((1.0 - z * z).sqrt() * a.cos(), (1.0 - z * z).sqrt() * a.sin(), z);
        // the WGSL encoder, in Rust
        let mut p = glam::Vec2::new(n.x, n.y) / (n.x.abs() + n.y.abs() + n.z.abs());
        if n.z < 0.0 {
            p = (glam::Vec2::ONE - glam::Vec2::new(p.y.abs(), p.x.abs()))
                * glam::Vec2::new(if p.x >= 0.0 { 1.0 } else { -1.0 }, if p.y >= 0.0 { 1.0 } else { -1.0 });
        }
        let e = (p * 0.5 + 0.5).clamp(glam::Vec2::ZERO, glam::Vec2::ONE) * 4095.0;
        let code = e.x.round() as u32 | ((e.y.round() as u32) << 12);
        worst = worst.max(aov::decode_normal(code).dot(n).clamp(-1.0, 1.0).acos().to_degrees());
    }
    assert!(worst < 0.07, "worst octahedral error {worst} deg");
}
