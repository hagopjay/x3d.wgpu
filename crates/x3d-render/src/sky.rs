//! X3D Background and TextureBackground on the GPU: the sky / ground colour gradient and the panorama cube
//! (see `shaders/sky.wgsl`). A plain one-colour background needs none of this: the scene pass clears to it.

use glam::{Mat3, Mat4, Vec3};
use x3d_scene::Background;

use crate::environment::{dir_to_face, texel_dir};
use crate::renderer::DEPTH_FORMAT;

pub const SHADER: &str = include_str!("shaders/sky.wgsl");
const STOPS: usize = 16;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SkyUniform {
    inv_view_proj: [[f32; 4]; 4],
    params: [f32; 4],
    flags: [f32; 4],
    sky: [[f32; 4]; STOPS],
    ground: [[f32; 4]; STOPS],
}

/// Colour stops (rgb, angle): colour 0 at angle 0, colour i at `angles[i-1]`. Angles must grow; a colour without an
/// angle is dropped (19775-1 24.2.1 asks for N − 1 angles for N colours).
fn stops(colors: &[Vec3], angles: &[f32]) -> (u32, [[f32; 4]; STOPS]) {
    let mut out = [[0.0; 4]; STOPS];
    let mut n = 0;
    let mut last = 0.0f32;
    for (i, c) in colors.iter().enumerate().take(STOPS) {
        let a = if i == 0 { 0.0 } else { angles.get(i - 1).copied().map(|a| a.max(last)).unwrap_or(f32::NAN) };
        if a.is_nan() {
            break;
        }
        last = a;
        out[i] = c.extend(a).into();
        n = i + 1;
    }
    (n as u32, out)
}

/// The six faces of a panorama resampled into a GPU cube (RGBA8, display-encoded), and its size.
/// A missing face is transparent, so the colours behind it show.
pub fn panorama_texels(faces: &[Option<image::RgbaImage>; 6]) -> Option<(u32, [Vec<u8>; 6])> {
    let size = faces.iter().flatten().map(|i| i.width().max(i.height())).max()?.clamp(16, 1024);
    let sample = |img: &image::RgbaImage, u: f32, v: f32| -> [f32; 4] {
        // Bilinear, clamped to the face.
        let (w, h) = (img.width() as f32, img.height() as f32);
        let (x, y) = ((u * w - 0.5).clamp(0.0, w - 1.0), (v * h - 0.5).clamp(0.0, h - 1.0));
        let (x0, y0) = (x.floor() as u32, y.floor() as u32);
        let (x1, y1) = ((x0 + 1).min(img.width() - 1), (y0 + 1).min(img.height() - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let p = |x, y| img.get_pixel(x, y).0.map(f32::from);
        let (a, b, c, d) = (p(x0, y0), p(x1, y0), p(x0, y1), p(x1, y1));
        std::array::from_fn(|k| (a[k] * (1.0 - fx) + b[k] * fx) * (1.0 - fy) + (c[k] * (1.0 - fx) + d[k] * fx) * fy)
    };
    let out = std::array::from_fn(|face| {
        let mut texels = Vec::with_capacity((size * size * 4) as usize);
        for y in 0..size {
            for x in 0..size {
                let (f, u, v) = dir_to_face(texel_dir(face, x, y, size));
                let px = faces[f].as_ref().map_or([0.0; 4], |img| sample(img, u, v));
                texels.extend(px.map(|c| c.round().clamp(0.0, 255.0) as u8));
            }
        }
        texels
    });
    Some((size, out))
}

/// The whole Background as a GPU cube (RGBA8, display-encoded, `size`² per face): the sky and ground colour
/// ramps with the panorama over them, as the sky pass draws it. What a GeneratedCubeMapTexture reflects here.
pub fn background_texels(b: &Background, panorama: &[Option<image::RgbaImage>; 6], size: u32) -> [Vec<u8>; 6] {
    let (n_sky, sky) = stops(&b.sky_colors, &b.sky_angles);
    let (n_ground, ground) = stops(&b.ground_colors, &b.ground_angles);
    let ramp = |n: u32, s: &[[f32; 4]; STOPS], angle: f32| -> Vec3 {
        let mut c = Vec3::from_slice(&s[0][..3]);
        for i in 1..n as usize {
            if angle <= s[i][3] {
                let (a, b) = (s[i - 1], s[i]);
                let t = ((angle - a[3]) / (b[3] - a[3]).max(1e-6)).clamp(0.0, 1.0);
                return Vec3::from_slice(&a[..3]).lerp(Vec3::from_slice(&b[..3]), t);
            }
            c = Vec3::from_slice(&s[i][..3]);
        }
        c
    };
    // The panorama's own cube, read at the nearest texel.
    let pano = panorama_texels(panorama);
    std::array::from_fn(|face| {
        let mut out = Vec::with_capacity((size * size * 4) as usize);
        for y in 0..size {
            for x in 0..size {
                let d = texel_dir(face, x, y, size);
                let from_zenith = d.y.clamp(-1.0, 1.0).acos();
                let from_nadir = std::f32::consts::PI - from_zenith;
                let mut c = ramp(n_sky, &sky, from_zenith);
                if n_ground > 0 && from_nadir <= ground[n_ground as usize - 1][3] {
                    c = ramp(n_ground, &ground, from_nadir);
                }
                let mut a = [c.x, c.y, c.z].map(|v| v * 255.0);
                if let Some((n, faces)) = &pano {
                    let (px, py) = ((x * n / size).min(n - 1), (y * n / size).min(n - 1));
                    let i = ((py * n + px) * 4) as usize;
                    let p = &faces[face][i..i + 4];
                    let alpha = f32::from(p[3]) / 255.0;
                    for k in 0..3 {
                        a[k] = a[k] * (1.0 - alpha) + f32::from(p[k]) * alpha;
                    }
                }
                out.extend(a.map(|v| v.round().clamp(0.0, 255.0) as u8));
                out.push(255);
            }
        }
        out
    })
}

#[derive(Debug)]
pub struct Sky {
    shader: wgpu::ShaderModule,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
    has_panorama: bool,
    background: Background,
    pipeline: Option<(wgpu::TextureFormat, u32, wgpu::RenderPipeline)>,
}

impl Sky {
    /// For `background` (call again when the scene changes). `panorama`: its faces, decoded.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        background: &Background,
        panorama: &[Option<image::RgbaImage>; 6],
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky uniform"),
            size: size_of::<SkyUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let texels = panorama_texels(panorama);
        let has_panorama = texels.is_some();
        let (size, faces) = texels.unwrap_or_else(|| (1, std::array::from_fn(|_| vec![0; 4])));
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sky panorama"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (f, texels) in faces.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: f as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                texels,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * size), rows_per_image: Some(size) },
                wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            );
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sky panorama"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        Self { shader, layout, uniform, bind, has_panorama, background: background.clone(), pipeline: None }
    }

    /// Write this frame's uniform and make sure a pipeline exists for the target.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: Mat4,
        projection: Mat4,
        format: wgpu::TextureFormat,
        samples: u32,
        decode: bool,
    ) {
        let rotation = Mat4::from_mat3(Mat3::from_mat4(view));
        let b = &self.background;
        let (n_sky, sky) = stops(&b.sky_colors, &b.sky_angles);
        let (n_ground, ground) = stops(&b.ground_colors, &b.ground_angles);
        let u = SkyUniform {
            inv_view_proj: (projection * rotation).inverse().to_cols_array_2d(),
            params: [n_sky.max(1) as f32, n_ground as f32, if decode { 1.0 } else { 0.0 }, 1.0 - b.transparency],
            flags: [0.0, 0.0, 0.0, if self.has_panorama { 1.0 } else { 0.0 }],
            sky,
            ground,
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        if self.pipeline.as_ref().is_some_and(|(f, s, _)| *f == format && *s == samples) {
            return;
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky"),
            bind_group_layouts: &[Some(&self.layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &self.shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        self.pipeline = Some((format, samples, pipeline));
    }

    /// Draw the sky over the cleared target, first thing in the pass.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) -> u32 {
        let Some((_, _, pipeline)) = &self.pipeline else { return 0 };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.draw(0..3, 0..1);
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stops_follow_the_angles_and_drop_colours_without_one() {
        let (n, s) = stops(&[Vec3::X, Vec3::Y, Vec3::Z], &[0.5]);
        assert_eq!(n, 2);
        assert_eq!(s[1], [0.0, 1.0, 0.0, 0.5]);
        let (n, _) = stops(&[Vec3::X], &[]);
        assert_eq!(n, 1);
    }

    #[test]
    fn a_missing_face_is_clear_and_a_present_one_lands_on_its_side() {
        // Only +Y (top): a red image.
        let mut faces: [Option<image::RgbaImage>; 6] = Default::default();
        faces[2] = Some(image::RgbaImage::from_pixel(8, 8, image::Rgba([255, 0, 0, 255])));
        let (size, texels) = panorama_texels(&faces).unwrap();
        let mid = ((size / 2 * size + size / 2) * 4) as usize;
        assert_eq!(&texels[2][mid..mid + 4], &[255, 0, 0, 255]);
        assert_eq!(texels[0][mid + 3], 0, "+X has no image");
    }

    #[test]
    fn the_sky_shader_validates() {
        let module = naga::front::wgsl::parse_str(SHADER).expect("parses");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .expect("validates");
    }
}
