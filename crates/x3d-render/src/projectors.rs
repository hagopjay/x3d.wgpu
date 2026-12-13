//! TextureProjector and TextureProjectorParallel on the GPU (see [`x3d_scene::projector`]).
//!
//! 🎨 **The shadow-map path, reused.** A projector is a spot light whose light is a picture. Its
//! matrix (world → projector clip space) is the same kind of matrix a spot light's shadow map uses,
//! so a projector with `shadows` TRUE simply asks the shadow plan for one more local layer: the
//! depth pass renders the scene from the projector, and the scene shader compares against it to
//! stop the picture at the first surface it meets. The pictures themselves sit in one 2D array
//! texture (one layer per projector, resized to [`SIZE`]²), bound at group 0, binding 8.

use glam::{Mat4, Vec3};
use x3d_scene::projector::{Projector, Volume};
use x3d_scene::{Aabb, Scene};

use crate::uniforms::{GpuProjector, MAX_PROJECTORS, SUN_CASCADES_MAX};

/// Texels across each projected picture.
pub const SIZE: u32 = 512;

#[derive(Debug)]
pub struct Projectors {
    /// The pictures (a 1×1 white array until a scene has projectors).
    pub view: wgpu::TextureView,
    /// The scene's projectors (the first [`MAX_PROJECTORS`]) and each picture's width / height
    /// (`None`: no picture, nothing projected).
    list: Vec<(Projector, Option<f32>)>,
    /// Each projector's node, placed (local → world).
    worlds: Vec<Mat4>,
    /// The array has room for every projector.
    full: bool,
}

impl Projectors {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let view = array(device, queue, 1, &[]);
        Self { view, list: Vec::new(), worlds: Vec::new(), full: false }
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Take a new scene's projectors and upload their pictures. True when [`Projectors::view`] is a
    /// new texture (the frame bind group must be rebuilt).
    pub fn set_scene(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &Scene) -> bool {
        if scene.projectors.len() > MAX_PROJECTORS {
            log::warn!(
                "{} TextureProjectors: the first {MAX_PROJECTORS} project, the rest are left out",
                scene.projectors.len()
            );
        }
        let mut pictures: Vec<Option<image::RgbaImage>> = Vec::new();
        self.list = scene
            .projectors
            .iter()
            .take(MAX_PROJECTORS)
            .map(|p| {
                let img = p.texture.as_ref().and_then(|t| {
                    crate::environment::open(t).map_err(|e| log::warn!("TextureProjector picture {e}; left out")).ok()
                });
                let aspect = img.as_ref().map(|i| i.width() as f32 / i.height().max(1) as f32);
                pictures.push(img);
                (p.clone(), aspect)
            })
            .collect();
        self.set_worlds(scene);
        let any = pictures.iter().any(Option::is_some);
        if !any && !self.full {
            return false;
        }
        self.view = if any { array(device, queue, SIZE, &pictures) } else { array(device, queue, 1, &[]) };
        self.full = any;
        true
    }

    /// Follow the projectors' Transforms.
    pub fn set_worlds(&mut self, scene: &Scene) {
        self.worlds = self
            .list
            .iter()
            .map(|(p, _)| scene.nodes.get(p.node as usize).map_or(Mat4::IDENTITY, |n| n.world))
            .collect();
    }

    /// Bits 0–3: which projectors reach a draw in `layer` inside these light scopes.
    pub fn mask(&self, layer: u32, scopes: &[u32]) -> u32 {
        self.list
            .iter()
            .enumerate()
            .filter(|(_, (p, aspect))| aspect.is_some() && p.layer == layer && p.reaches(scopes))
            .fold(0, |mask, (i, _)| mask | 1 << i)
    }

    /// This frame's projectors for the frame uniform. With `shadows`, the ones that ask for it take
    /// local shadow layers after the lights' (`plan.mats` and `plan.passes` grow), while `layers`
    /// (the budget's local layer count) lasts.
    pub fn frame(
        &self,
        bounds: &Aabb,
        plan: Option<&mut crate::shadows::ShadowPlan>,
        layers: u32,
    ) -> ([GpuProjector; MAX_PROJECTORS], u32) {
        let mut out = [bytemuck::Zeroable::zeroed(); MAX_PROJECTORS];
        let scene = if bounds.is_empty() { (Vec3::ZERO, 1.0) } else { (bounds.center(), bounds.size().length() * 0.5) };
        let mut plan = plan;
        for (i, ((p, aspect), m)) in self.list.iter().zip(&self.worlds).enumerate() {
            let Some(aspect) = *aspect else { continue };
            let view_proj = p.view_proj(*m, aspect, scene);
            let (eye, dir, _) = p.placed(*m);
            let mut shadow = -1.0;
            if p.on
                && p.shadows
                && let Some(plan) = plan.as_deref_mut()
            {
                let used = plan.passes.iter().filter(|&&m| m >= SUN_CASCADES_MAX).count();
                let m = SUN_CASCADES_MAX + used;
                if (used as u32) < layers && m < plan.mats.len() {
                    plan.mats[m] = view_proj;
                    plan.passes.push(m);
                    shadow = m as f32;
                } else {
                    log::debug!("TextureProjector {i}: no shadow layer left; it projects through everything");
                }
            }
            out[i] = GpuProjector {
                view_proj: view_proj.to_cols_array_2d(),
                color: (p.color * p.intensity).extend(if p.on { 1.0 } else { 0.0 }).to_array(),
                origin: eye.extend(if matches!(p.volume, Volume::Parallel { .. }) { 1.0 } else { 0.0 }).to_array(),
                direction: dir.extend(p.shadow_intensity).to_array(),
                params: [shadow, i as f32, 0.0, 0.0],
            };
        }
        (out, self.list.len() as u32)
    }
}

/// A 2D array texture of `size`² RGBA8 layers (display-encoded, as the pictures are): one per
/// picture, white where there is none.
fn array(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: u32,
    pictures: &[Option<image::RgbaImage>],
) -> wgpu::TextureView {
    // Two layers at least: WebGL2 decides "2D or array" from the layer count, and the shader reads an array.
    let layers = (pictures.len() as u32).max(crate::textures::ARRAY_MIN_LAYERS);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("projector pictures"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for layer in 0..layers {
        let img = match pictures.get(layer as usize) {
            Some(Some(img)) => image::imageops::resize(img, size, size, image::imageops::FilterType::Triangle),
            _ => image::RgbaImage::from_pixel(size, size, image::Rgba([255; 4])),
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z: layer },
                aspect: wgpu::TextureAspect::All,
            },
            &img,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * size), rows_per_image: Some(size) },
            wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        );
    }
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}
