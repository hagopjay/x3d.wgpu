//! Two-phase Hi-Z occlusion culling: less work, the same picture.
//!
//! Witnesses:
//!   1. 100 boxes behind a wall: the GPU keeps only the wall and the boxes in front of it
//!      from the second frame on (frustum culling alone keeps all of them), and every frame's pixels equal the
//!      frustum-culled ones, with and without MSAA.
//!   2. No popping: after a frame where the boxes are hidden, the camera swings round to see them
//!      and the very first frame from there already equals the frustum-culled picture.
#![allow(clippy::unwrap_used)]

use x3d_render::cull::Cull;
use x3d_render::headless::{Offscreen, camera_for};
use x3d_render::{Gpu, RenderSettings, Renderer};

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

const FRONT: usize = 3;
const HIDDEN: usize = 100;

fn scene() -> x3d_scene::Scene {
    let mut s = String::from(
        r#"<X3D><Scene>
  <Viewpoint position="0 1 14" orientation="0 1 0 0"/>
  <NavigationInfo headlight="true"/>
  <Shape><Appearance><Material diffuseColor="0.7 0.7 0.75"/></Appearance><Box size="16 8 0.4"/></Shape>
"#,
    );
    for k in 0..FRONT {
        let x = k as f32 * 3.0 - 3.0;
        s.push_str(&format!(
            "  <Transform translation='{x} -1 2'><Shape><Appearance><Material diffuseColor='1 0.4 0.2'/></Appearance><Sphere radius='0.6'/></Shape></Transform>\n"
        ));
    }
    for k in 0..HIDDEN {
        let (x, z) = ((k % 10) as f32 * 1.4 - 6.3, -2.0 - (k / 10) as f32 * 1.4);
        let alpha = if k % 10 == 3 { " transparency='0.5'" } else { "" };
        s.push_str(&format!(
            "  <Transform translation='{x} -1 {z}'><Shape><Appearance><Material diffuseColor='0.2 0.6 1'{alpha}/></Appearance><Box size='0.8 0.8 0.8'/></Shape></Transform>\n"
        ));
    }
    s.push_str("</Scene></X3D>");
    x3d_scene::parse_str(&s).unwrap()
}

struct Run {
    renderer: Renderer,
    target: Offscreen,
}

impl Run {
    fn new(gpu: &Gpu, scene: &x3d_scene::Scene, msaa: u32) -> Self {
        let mut renderer = Renderer::new(gpu, wgpu::TextureFormat::Rgba8Unorm, msaa);
        renderer.set_scene(scene);
        let target = Offscreen::new(&gpu.device, (240, 160), renderer.color_format());
        Self { renderer, target }
    }
    fn frame(&mut self, gpu: &Gpu, camera: &x3d_render::OrbitCamera, cull: Cull) -> (image::RgbaImage, Option<u32>) {
        let settings = RenderSettings { cull, ..Default::default() };
        self.renderer.render(&self.target.view, self.target.size, camera, &settings);
        (self.target.read(gpu).unwrap(), self.renderer.gpu_visible())
    }
}

#[test]
fn hidden_boxes_are_culled_and_the_picture_is_unchanged() {
    let Some(gpu) = gpu() else { return };
    if !gpu.budget.gpu_cull {
        eprintln!("SKIPPED: no compute on {}", gpu.describe());
        return;
    }
    let scene = scene();
    let camera = camera_for(&scene, None);
    for msaa in [1, 4] {
        let mut frustum = Run::new(&gpu, &scene, msaa);
        let mut occl = Run::new(&gpu, &scene, msaa);
        for f in 0..3 {
            let (a, va) = frustum.frame(&gpu, &camera, Cull::Gpu);
            let (b, vb) = occl.frame(&gpu, &camera, Cull::Occlusion);
            eprintln!("msaa {msaa} frame {f}: visible frustum {va:?}, occlusion {vb:?}");
            assert!(a == b, "msaa {msaa} frame {f}: pixels differ");
            assert_eq!(va, Some((1 + FRONT + HIDDEN) as u32), "frustum keeps everything");
            // The first frame has no history: phase 1 draws nothing, so the Hi-Z hides nothing.
            if f > 0 {
                assert_eq!(vb, Some((1 + FRONT) as u32), "occlusion keeps the wall and the spheres");
            }
        }
    }
}

#[test]
fn uncovered_boxes_appear_on_the_first_frame() {
    let Some(gpu) = gpu() else { return };
    if !gpu.budget.gpu_cull {
        eprintln!("SKIPPED: no compute on {}", gpu.describe());
        return;
    }
    let scene = scene();
    let front = camera_for(&scene, None);
    let mut above = front;
    above.orbit(0.0, 110.0); // swing up over the wall: the boxes come into view
    let mut frustum = Run::new(&gpu, &scene, 4);
    let mut occl = Run::new(&gpu, &scene, 4);
    occl.frame(&gpu, &front, Cull::Occlusion);
    occl.frame(&gpu, &front, Cull::Occlusion);
    let (a, va) = frustum.frame(&gpu, &above, Cull::Gpu);
    let (b, vb) = occl.frame(&gpu, &above, Cull::Occlusion);
    eprintln!("from above: visible frustum {va:?}, occlusion {vb:?}");
    assert!(vb.unwrap() > (1 + FRONT) as u32 + 20, "the boxes are visible from above");
    assert!(a == b, "the first frame from above equals the frustum-culled one");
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
