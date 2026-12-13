//! S7 perception witness. `perceive()` reads the GPU ObjectId view; the witness is independent of it:
//! CPU rays through pixel centres, intersected with the scene's own triangles (Möller–Trumbore) and, for
//! splats, with each Gaussian's alpha-½ ellipsoid. Over 1,000 random viewpoints the label each ray hits
//! first must match the ID image at that pixel.
//! Controls (must fail): the same viewpoints with the occluder left out of the ID pass only (it gets
//! `transparency='1'`, which the ID view treats as nobody's) while the rays still see it — "an occluded
//! object reported as visible". The splat test plants the same fault with a box hiding a splat cloud.

use glam::{Vec3, Vec4};
use x3d_render::camera::OrbitCamera;
use x3d_render::headless::camera_for;
use x3d_render::perception::{label_image, perceive, summarise};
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

fn load(xml: &str) -> Scene {
    let opts = x3d_scene::LoadOptions { segments: 12, ..Default::default() };
    let mut s = x3d_scene::parse_str_with(xml, &opts).expect("parse");
    s.advance(0.0);
    s
}

const SCENE: &str = r#"<X3D version='4.0'><Scene>
<ProtoDeclare name='Crate' appinfo='x3d:Activatable/1'><ProtoInterface>
  <field name='active' type='SFBool' accessType='initializeOnly' value='false'/>
  <field name='activate' type='SFBool' accessType='inputOnly'/>
  <field name='isActive' type='SFBool' accessType='outputOnly'/></ProtoInterface>
  <ProtoBody><Transform><Shape><Appearance><Material diffuseColor='0.8 0.5 0.2'/></Appearance><Box size='1 1 1'/></Shape></Transform></ProtoBody></ProtoDeclare>
<Transform DEF='Ground' translation='0 -0.5 0'><Shape><Appearance><Material/></Appearance><Box size='14 0.2 14'/></Shape></Transform>
<Transform DEF='Wall' translation='0 1 1.5'><Shape><Appearance><Material WALL/></Appearance><Box size='4 3 0.3'/></Shape></Transform>
<Transform DEF='Hidden' translation='0 0.6 0'><Shape><Appearance><Material diffuseColor='1 0 0'/></Appearance><Sphere radius='0.7'/></Shape></Transform>
<Transform DEF='Left' translation='-3.5 0.5 -1'><Shape><Appearance><Material diffuseColor='0 1 0'/></Appearance><Cone bottomRadius='0.8' height='2'/></Shape></Transform>
<Transform translation='3.5 0.5 -1.5'><Shape><Appearance><Material diffuseColor='0 0 1'/></Appearance><Cylinder radius='0.6' height='2'/></Shape></Transform>
<Transform translation='2 0.1 3'><ProtoInstance DEF='CrateA' name='Crate'/></Transform>
<Transform translation='-2 0.1 3.5'><ProtoInstance name='Crate'/></Transform>
</Scene></X3D>"#;

/// World-space triangles with their labels.
fn triangles(scene: &Scene) -> Vec<([Vec3; 3], u32)> {
    let mut out = Vec::new();
    for d in &scene.draws {
        if d.mesh.topology != x3d_scene::scene::Topology::Triangles || d.material.transparency >= 0.5 {
            continue;
        }
        let p = |i: u32| d.transform.transform_point3(Vec3::from(d.mesh.vertices[i as usize].position));
        for t in d.mesh.indices.chunks_exact(3) {
            out.push(([p(t[0]), p(t[1]), p(t[2])], d.label + 1));
        }
    }
    out
}

fn ray(cam: &OrbitCamera, size: (u32, u32), x: u32, y: u32) -> (Vec3, Vec3) {
    let aspect = size.0 as f32 / size.1 as f32;
    let inv = (cam.projection(aspect) * cam.view()).inverse();
    let nx = 2.0 * (x as f32 + 0.5) / size.0 as f32 - 1.0;
    let ny = 1.0 - 2.0 * (y as f32 + 0.5) / size.1 as f32;
    let a = inv * Vec4::new(nx, ny, 0.0, 1.0);
    let b = inv * Vec4::new(nx, ny, 1.0, 1.0);
    let (a, b) = (a.truncate() / a.w, b.truncate() / b.w);
    (a, (b - a).normalize())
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

/// The label the rays see at sample pixels, 0 for nothing.
fn reference(
    tris: &[([Vec3; 3], u32)],
    spheres: &[(Vec3, f32, u32)],
    cam: &OrbitCamera,
    size: (u32, u32),
    samples: &[(u32, u32)],
) -> Vec<u32> {
    samples
        .iter()
        .map(|&(x, y)| {
            let (o, d) = ray(cam, size, x, y);
            let mut best = (f32::INFINITY, 0u32);
            for (t, l) in tris {
                if let Some(w) = hit(o, d, t)
                    && w < best.0
                {
                    best = (w, *l);
                }
            }
            for &(c, r, l) in spheres {
                let oc = o - c;
                let b = oc.dot(d);
                let disc = b * b - (oc.dot(oc) - r * r);
                if disc >= 0.0 {
                    let w = -b - disc.sqrt();
                    if w > 1e-4 && w < best.0 {
                        best = (w, l);
                    }
                }
            }
            best.1
        })
        .collect()
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn viewpoints(scene: &Scene, n: usize) -> Vec<OrbitCamera> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            let mut c = camera_for(scene, None);
            c.target = Vec3::new(rng.f() * 2.0 - 1.0, 0.5 * rng.f(), rng.f() * 2.0 - 1.0);
            c.distance = 6.0 + 8.0 * rng.f();
            c.yaw = std::f32::consts::TAU * rng.f();
            c.pitch = 0.05 + 0.9 * rng.f();
            c.field_of_view = 0.8;
            c
        })
        .collect()
}

/// (mismatching samples, samples) over all viewpoints, and how often `watch` was reported visible.
fn compare(
    gpu: &Gpu,
    id_scene: &Scene,
    ref_scene: &Scene,
    spheres: &[(Vec3, f32, u32)],
    views: &[OrbitCamera],
    watch: &str,
) -> (usize, usize, usize) {
    let size = (160u32, 90u32);
    let mut r = Renderer::new(gpu, wgpu::TextureFormat::Rgba8Unorm, 1);
    r.set_scene(id_scene);
    let tris = triangles(ref_scene);
    let samples: Vec<(u32, u32)> =
        (0..14).flat_map(|j| (0..24).map(move |i| (3 + i * 160 / 24, 3 + j * 90 / 14))).collect();
    let (mut bad, mut all, mut seen_watch) = (0, 0, 0);
    let mut pairs: std::collections::BTreeMap<(u32, u32), usize> = Default::default();
    for cam in views {
        let scope = std::env::var("PERCEPTION_DEBUG")
            .is_ok()
            .then(|| gpu.device.push_error_scope(wgpu::ErrorFilter::Validation));
        let ids = label_image(gpu, &mut r, cam, size);
        if let Some(sc) = scope {
            if let Some(e) = pollster::block_on(sc.pop()) {
                eprintln!("validation error: {e}");
            }
        }
        if let Ok(dir) = std::env::var("PERCEPTION_DUMP")
            && all == 0
        {
            let pal = [
                [0u8, 0, 0],
                [255, 80, 80],
                [80, 255, 80],
                [80, 80, 255],
                [255, 255, 0],
                [0, 255, 255],
                [255, 0, 255],
                [200, 200, 200],
                [255, 140, 0],
            ];
            let mut img = image::RgbaImage::new(size.0, size.1);
            for (i, &id) in ids.iter().enumerate() {
                let c = pal[(id as usize).min(pal.len() - 1)];
                img.put_pixel(i as u32 % size.0, i as u32 / size.0, image::Rgba([c[0], c[1], c[2], 255]));
            }
            let want = reference(
                &tris,
                spheres,
                cam,
                size,
                &(0..size.1).flat_map(|y| (0..size.0).map(move |x| (x, y))).collect::<Vec<_>>(),
            );
            let mut img2 = image::RgbaImage::new(size.0, size.1);
            for (i, &id) in want.iter().enumerate() {
                let c = pal[(id as usize).min(pal.len() - 1)];
                img2.put_pixel(i as u32 % size.0, i as u32 / size.0, image::Rgba([c[0], c[1], c[2], 255]));
            }
            img.save(format!("{dir}/ids.png")).unwrap();
            img2.save(format!("{dir}/rays.png")).unwrap();
        }
        let want = reference(&tris, spheres, cam, size, &samples);
        if std::env::var("PERCEPTION_DEBUG").is_ok() {
            let nz = ids.iter().filter(|&&i| i != 0).count();
            let wz = want.iter().filter(|&&i| i != 0).count();
            if nz == 0 && wz > 0 {
                eprintln!("empty ID image at view {} (rays hit {wz} samples)", all / samples.len());
            }
        }
        for (&(x, y), w) in samples.iter().zip(want) {
            all += 1;
            let got = ids[(y * size.0 + x) as usize];
            if got != w {
                bad += 1;
                if std::env::var("PERCEPTION_DEBUG").is_ok() {
                    *pairs.entry((got, w)).or_insert(0usize) += 1;
                }
            }
        }
        if summarise(id_scene, &ids, size).iter().any(|s| s.def == watch && s.pixels > 20) {
            seen_watch += 1;
        }
    }
    if !pairs.is_empty() {
        eprintln!("mismatches (id pass, rays) -> count: {pairs:?}");
    }
    (bad, all, seen_watch)
}

#[test]
fn perceive_matches_ray_casting_over_1000_viewpoints_and_catches_a_missing_occluder() {
    let Some(gpu) = gpu() else { return };
    let solid = load(&SCENE.replace("WALL", "diffuseColor='0.6 0.6 0.6'"));
    let ghost = load(&SCENE.replace("WALL", "transparency='1'"));
    let views = viewpoints(&solid, 1000);
    // Witness: ID pass and rays on the same scene.
    let (bad, all, hidden) = compare(&gpu, &solid, &solid, &[], &views, "Hidden");
    let rate = bad as f64 / all as f64;
    eprintln!("witness: {bad} of {all} samples differ ({:.3} %); 'Hidden' seen in {hidden} views", 100.0 * rate);
    assert!(rate < 0.01, "perceive disagrees with ray casting on {:.2} % of samples", 100.0 * rate);
    // Control: the ID pass misses the wall; the rays do not. It must be caught.
    let (cbad, call, chidden) = compare(&gpu, &ghost, &solid, &[], &views, "Hidden");
    let crate_ = cbad as f64 / call as f64;
    eprintln!("control: {cbad} of {call} samples differ ({:.3} %); 'Hidden' seen in {chidden} views", 100.0 * crate_);
    assert!(crate_ > 10.0 * rate.max(1e-4), "the planted fault (occluder missing) was not caught");
    assert!(chidden > hidden, "with the wall gone, the hidden sphere must be reported in more views");
}

#[test]
fn labels_carry_the_proto_instance_and_its_trait() {
    let Some(gpu) = gpu() else { return };
    let scene = load(&SCENE.replace("WALL", "diffuseColor='0.6 0.6 0.6'"));
    let mut r = Renderer::new(&gpu, wgpu::TextureFormat::Rgba8Unorm, 1);
    r.set_scene(&scene);
    let mut cam = camera_for(&scene, None);
    cam.target = Vec3::new(0.0, 0.3, 2.5);
    (cam.distance, cam.yaw, cam.pitch, cam.field_of_view) = (9.0, 0.0, 0.5, 0.9);
    let seen = perceive(&gpu, &mut r, &scene, &cam, (320, 180));
    eprintln!("{}", x3d_render::perception::describe(&seen));
    let crate_a =
        seen.iter().find(|s| s.instance.as_ref().is_some_and(|i| i.0 == "CrateA")).expect("CrateA is in view");
    assert_eq!(crate_a.instance.as_ref().unwrap().1, "Crate");
    assert_eq!(crate_a.instance.as_ref().unwrap().2, vec!["x3d:Activatable/1".to_owned()]);
    assert!(
        seen.iter().any(|s| s.instance.as_ref().is_some_and(|i| i.0 != "CrateA" && i.1 == "Crate")),
        "the anonymous Crate too"
    );
    assert!(seen.iter().all(|s| s.def != "Hidden"), "the sphere behind the wall is not visible from the front");
}

/// D6: splat groups. A cloud of round splats; rays see each splat's alpha-½ sphere.
#[test]
fn splat_groups_match_ray_casting_and_a_box_hides_one() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng(77);
    let (mut pos, mut sph) = (String::new(), Vec::new());
    let (s, op) = (0.22f32, 0.9f32);
    let r_half = s * (2.0 * (2.0 * op).ln()).sqrt(); // op exp(-d²/2) = ½
    for _ in 0..150 {
        let c = Vec3::new(rng.f() * 3.0 - 1.5, rng.f() * 1.5 + 0.3, rng.f() * 1.0 - 4.0);
        pos.push_str(&format!("{} {} {} ", c.x, c.y, c.z));
        sph.push(c);
    }
    let n = sph.len();
    let cloud = |def: &str, p: &str| {
        format!(
            "<Transform><GaussianSplats DEF='{def}' positions='{p}' scales='{}' opacities='{}' sphericalHarmonicsDegree0Coef0='{}'/></Transform>",
            format!("{s} {s} {s} ").repeat(n),
            format!("{op} ").repeat(n),
            "1 1 1 ".repeat(n)
        )
    };
    let hidden_pos: String = sph.iter().map(|c| format!("{} {} {} ", c.x * 0.3, c.y * 0.4 + 0.2, c.z + 5.5)).collect();
    let xml = |box_mat: &str| {
        format!(
            "<X3D version='4.0'><Scene>{}{}<Transform DEF='Shield' translation='0 0.7 3.6'><Shape><Appearance><Material {box_mat}/></Appearance><Box size='3.4 2.4 0.2'/></Shape></Transform></Scene></X3D>",
            cloud("Cloud", &pos),
            cloud("Behind", &hidden_pos)
        )
    };
    let solid = load(&xml("diffuseColor='0.5 0.5 0.5'"));
    let ghost = load(&xml("transparency='1'"));
    let label = |sc: &Scene, d: &str| sc.splats.iter().find(|c| c.def == d).unwrap().label + 1;
    let mut spheres: Vec<(Vec3, f32, u32)> = sph.iter().map(|&c| (c, r_half, label(&solid, "Cloud"))).collect();
    let l_behind = label(&solid, "Behind");
    spheres.extend(sph.iter().map(|c| (Vec3::new(c.x * 0.3, c.y * 0.4 + 0.2, c.z + 5.5), r_half, l_behind)));
    // Front views, through the box towards the clouds.
    let views: Vec<OrbitCamera> = (0..100)
        .map(|k| {
            let mut c = camera_for(&solid, None);
            c.target = Vec3::new(0.0, 0.9, 0.0);
            // Nearly head-on, through the shield; the scene radius covers the splats (bounds count meshes only).
            (c.distance, c.yaw, c.pitch, c.field_of_view) =
                (7.0 + (k % 5) as f32 * 0.5, (k as f32 * 0.002) - 0.1, 0.02 + 0.001 * k as f32, 0.9);
            c.scene_radius = 12.0;
            c
        })
        .collect();
    let (bad, all, behind) = compare(&gpu, &solid, &solid, &spheres, &views, "Behind");
    eprintln!(
        "splats witness: {bad} of {all} samples differ ({:.2} %); 'Behind' seen in {behind} views",
        100.0 * bad as f64 / all as f64
    );
    // Splats are blended and sorted by centre; rays see exact spheres. A few per cent differ at the edges.
    assert!((bad as f64) < 0.05 * all as f64);
    let (cbad, call, cbehind) = compare(&gpu, &ghost, &solid, &spheres, &views, "Behind");
    eprintln!("splats control: {cbad} of {call} differ; 'Behind' seen in {cbehind} views");
    assert!(cbehind > behind, "with the shield gone the hidden group must be reported");
    assert!(cbad > 2 * bad.max(1), "the planted fault was not caught");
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
