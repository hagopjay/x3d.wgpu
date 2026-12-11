//! Live GeneratedCubeMapTexture: the scene drawn into six faces from the shape that reflects it.
//!
//! 🎨 **Six 90° pictures.** A cube map is six square pictures taken from one point, one along each
//! axis. To make the one a shiny shape reflects, stand at the shape's centre, leave the shape itself
//! out (it would only see its own inside), and draw the rest of the scene six times with a 90°
//! camera. The Background goes in first, from the cube the Background approximation already builds.
//! The surface then looks the reflected view ray up in the cube, as for any other cube map.
//!
//! 🎨 **Which way is up on a face.** GPUs read a cube face with +u to the right and +v *down*, and
//! name the directions so that, seen from inside, each face is a mirror image of what a camera at
//! the centre would see. So each face is drawn with a mirrored projection (x flipped), and the
//! pipelines that draw into a cube wind their front faces clockwise to match. [`face_view`] holds
//! the six cameras; a test checks them against `x3d_scene::cubemap::texel_dir`, the same convention
//! the CPU uses to fill cubes.
//!
//! Layer 0's Fog reaches into the faces, as it reaches the shape.
//!
//! X3D `update` (19775-1 34.4.4): ALWAYS draws the faces every frame; NEXT_FRAME_ONLY and NONE draw
//! them once, the first time the shape is drawn (the standard leaves a NONE cube's first contents
//! open; a picture of the scene is the useful choice). Only layer 0 is drawn into a cube, without
//! ComposedShaders, the clustered lights past the frame's 16, particles or splats.

use glam::{Mat4, Vec3};

use crate::textures::GENERATED_FORMAT;
use crate::uniforms::FrameUniform;

/// The camera of cube face `face` (GPU order +X −X +Y −Y +Z −Z) at `eye`: world → view.
pub fn face_view(face: usize, eye: Vec3) -> Mat4 {
    let (dir, up) = match face {
        0 => (Vec3::X, Vec3::Y),
        1 => (Vec3::NEG_X, Vec3::Y),
        2 => (Vec3::Y, Vec3::NEG_Z),
        3 => (Vec3::NEG_Y, Vec3::Z),
        4 => (Vec3::Z, Vec3::Y),
        _ => (Vec3::NEG_Z, Vec3::Y),
    };
    glam::camera::rh::view::look_at_mat4(eye, eye + dir, up)
}

/// The 90° projection of every face, mirrored in x (see the module notes); wgpu's depth range 0..1.
pub fn face_projection(near: f32, far: f32) -> Mat4 {
    Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0))
        * glam::camera::rh::proj::directx::perspective(std::f32::consts::FRAC_PI_2, 1.0, near, far)
}

/// The frame uniform for drawing face `face` of a `size`² cube from `eye`, made from the main
/// frame's (lights, shadows, fog, clip planes stay; the camera, the target and the debug view go).
pub fn face_frame(main: &FrameUniform, face: usize, eye: Vec3, size: u32, (near, far): (f32, f32)) -> FrameUniform {
    let view = face_view(face, eye);
    let view_proj = face_projection(near, far) * view;
    let mut f = *main;
    f.view_proj = view_proj.to_cols_array_2d();
    f.view = view.to_cols_array_2d();
    f.camera_pos = eye.extend(main.camera_pos[3]).to_array();
    // Lit, and encoded by the shader: the cube is a plain (not sRGB) RGBA8 texture, clipped to 1.
    f.params[1] = 0;
    f.params[3] &= !(1 | 4);
    f.near_far = [near, far, near, far];
    f.viewport = [size as f32, size as f32, main.viewport[2], 0.0];
    // The light clusters were built for the main camera's view.
    f.clusters[3] = 0;
    f.layers[0].view_proj = f.view_proj;
    f.layers[0].eye = eye.extend(0.0).to_array();
    f.layers[0].depth = [1.0, 0.0, 0.0, 0.0];
    f.layers[0].rect = [-1.0, -1.0, 1.0, 1.0];
    f
}

/// Near and far planes for a cube at `eye` in a scene with these bounds.
pub fn near_far(eye: Vec3, bounds: &x3d_scene::Aabb) -> (f32, f32) {
    let (centre, r) = if bounds.is_empty() { (eye, 1.0) } else { (bounds.center(), bounds.size().length() * 0.5) };
    let near = (r * 0.002).max(0.005);
    let far = (eye.distance(centre) + r) * 1.5 + near * 10.0;
    (near, far)
}

const SKY_WGSL: &str = r"
struct Face { index: vec4u, size: vec4f, inv: mat4x4f }
@group(0) @binding(0) var<uniform> face: Face;
@group(0) @binding(1) var background: texture_cube<f32>;
@group(0) @binding(2) var s: sampler;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(p * 2.0 - 1.0, 1.0, 1.0);
}

// The direction through this texel of the face (x3d_scene::cubemap::texel_dir); index 6 is a
// RenderedTexture's camera, whose ray comes from the inverse of its projection and turn.
@fragment
fn fs(@builtin(position) at: vec4f) -> @location(0) vec4f {
    if face.index.x == 6u {
        let ndc = vec2f(2.0 * at.x / face.size.x - 1.0, 1.0 - 2.0 * at.y / face.size.y);
        let far = face.inv * vec4f(ndc, 1.0, 1.0);
        let near = face.inv * vec4f(ndc, 0.0, 1.0);
        return textureSampleLevel(background, s, far.xyz / far.w - near.xyz / near.w, 0.0);
    }
    let u = 2.0 * at.x / face.size.x - 1.0;
    let v = 2.0 * at.y / face.size.x - 1.0;
    var d: vec3f;
    switch face.index.x {
        case 0u: { d = vec3f(1.0, -v, -u); }
        case 1u: { d = vec3f(-1.0, -v, u); }
        case 2u: { d = vec3f(u, 1.0, v); }
        case 3u: { d = vec3f(u, -1.0, -v); }
        case 4u: { d = vec3f(u, -v, 1.0); }
        default: { d = vec3f(-u, -v, -1.0); }
    }
    return textureSampleLevel(background, s, d, 0.0);
}
";

/// The GPU side: the Background pass into a face, and each cube's six frame uniforms.
#[derive(Debug)]
pub struct Reflect {
    sky: wgpu::RenderPipeline,
    sky_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Face index and size, one 256-byte slot per (cube, face) drawn this frame.
    sky_uniforms: wgpu::Buffer,
    /// Six frame uniforms per cube (by cube id).
    frames: std::collections::HashMap<u32, [wgpu::Buffer; 6]>,
    /// One frame uniform per RenderedTexture (by its id).
    camera_frames: std::collections::HashMap<u32, wgpu::Buffer>,
}

/// The most cubes drawn in one frame (each is six passes over the scene).
pub const MAX_PER_FRAME: usize = 8;
/// The most RenderedTextures drawn in one frame (see `rendered.rs`).
pub const MAX_RENDERED: usize = 8;
const SLOT: u64 = 256;
/// The `Face` uniform: index, size, and a RenderedTexture's inverse projection.
const FACE_BYTES: u64 = 96;
/// Slots: six per cube, then one per RenderedTexture.
const SLOTS: usize = 6 * MAX_PER_FRAME + MAX_RENDERED;

impl Reflect {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cube face background"),
            source: wgpu::ShaderSource::Wgsl(SKY_WGSL.into()),
        });
        let sky_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cube face background"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(FACE_BYTES),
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
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cube face background"),
            bind_group_layouts: &[Some(&sky_layout)],
            immediate_size: 0,
        });
        let sky = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cube face background"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::renderer::DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(GENERATED_FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        // Slot k·6 + f holds face index f (written once) and the cube's size (written per frame); the
        // slots after the cubes' hold index 6 (a RenderedTexture).
        let mut bytes = vec![0u8; SLOT as usize * SLOTS];
        for slot in 0..SLOTS {
            let index = if slot < 6 * MAX_PER_FRAME { (slot % 6) as u32 } else { 6 };
            bytes[slot * SLOT as usize..][..4].copy_from_slice(&index.to_le_bytes());
        }
        let sky_uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cube face index"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&sky_uniforms, 0, &bytes);
        Self {
            sky,
            sky_layout,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("cube face background"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            sky_uniforms,
            frames: std::collections::HashMap::new(),
            camera_frames: std::collections::HashMap::new(),
        }
    }

    /// Forget the frame uniforms of cubes and RenderedTextures a new scene no longer has.
    pub fn keep(&mut self, ids: &[u32]) {
        self.frames.retain(|id, _| ids.contains(id));
        self.camera_frames.retain(|id, _| ids.contains(id));
    }

    /// RenderedTexture `id`'s frame uniform buffer, written with this frame's.
    pub fn write_camera_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: u32,
        frame: &FrameUniform,
    ) -> &wgpu::Buffer {
        let buffer = self.camera_frames.entry(id).or_insert_with(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RenderedTexture frame"),
                size: size_of::<FrameUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        queue.write_buffer(buffer, 0, bytemuck::bytes_of(frame));
        buffer
    }

    /// Cube `id`'s six frame uniform buffers, written with this frame's face frames.
    pub fn write_frames(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: u32,
        frames: &[FrameUniform; 6],
    ) -> &[wgpu::Buffer; 6] {
        let buffers = self.frames.entry(id).or_insert_with(|| {
            std::array::from_fn(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cube face frame"),
                    size: size_of::<FrameUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
        });
        for (b, f) in buffers.iter().zip(frames) {
            queue.write_buffer(b, 0, bytemuck::bytes_of(f));
        }
        buffers
    }

    /// The Background bind group for cube number `k` of this frame (its six faces' slots).
    pub fn sky_group(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        k: usize,
        size: u32,
        background: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        for f in 0..6 {
            let at = (k * 6 + f) as u64 * SLOT + 16;
            queue.write_buffer(&self.sky_uniforms, at, bytemuck::cast_slice(&[size as f32, 0.0, 0.0, 0.0]));
        }
        self.sky_group_on(device, background)
    }

    fn sky_group_on(&self, device: &wgpu::Device, background: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cube face background"),
            layout: &self.sky_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.sky_uniforms,
                        offset: 0,
                        size: wgpu::BufferSize::new(FACE_BYTES),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(background) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        })
    }

    /// The Background bind group for RenderedTexture number `k` of this frame: `inv` turns clip space
    /// into directions (the inverse of its projection times its view without the move).
    pub fn camera_sky_group(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        k: usize,
        (width, height): (u32, u32),
        inv: glam::Mat4,
        background: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let at = (6 * MAX_PER_FRAME + k) as u64 * SLOT + 16;
        queue.write_buffer(&self.sky_uniforms, at, bytemuck::cast_slice(&[width as f32, height as f32, 0.0, 0.0]));
        queue.write_buffer(&self.sky_uniforms, at + 16, bytemuck::cast_slice(&inv.to_cols_array()));
        self.sky_group_on(device, background)
    }

    /// Draw the Background into this frame's RenderedTexture number `k`.
    pub fn draw_camera_sky(&self, pass: &mut wgpu::RenderPass<'_>, group: &wgpu::BindGroup, k: usize) {
        pass.set_pipeline(&self.sky);
        pass.set_bind_group(0, group, &[((6 * MAX_PER_FRAME + k) as u64 * SLOT) as u32]);
        pass.draw(0..3, 0..1);
    }

    /// Draw the Background into face `face` of this frame's cube number `k`.
    pub fn draw_sky(&self, pass: &mut wgpu::RenderPass<'_>, group: &wgpu::BindGroup, k: usize, face: usize) {
        pass.set_pipeline(&self.sky);
        pass.set_bind_group(0, group, &[((k * 6 + face) as u64 * SLOT) as u32]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use x3d_scene::cubemap::texel_dir;

    #[test]
    fn each_face_camera_sees_its_texels_where_the_gpu_reads_them() {
        let size = 8;
        let proj = face_projection(0.1, 100.0);
        for face in 0..6 {
            let vp = proj * face_view(face, Vec3::ZERO);
            for (x, y) in [(0, 0), (7, 0), (0, 7), (5, 2), (3, 6)] {
                let d = texel_dir(face, x, y, size);
                let ndc = vp.project_point3(d * 10.0);
                // Pixel centres: x right, y down.
                let px = (ndc.x * 0.5 + 0.5) * size as f32 - 0.5;
                let py = (0.5 - ndc.y * 0.5) * size as f32 - 0.5;
                assert!(
                    (px - x as f32).abs() < 1e-3 && (py - y as f32).abs() < 1e-3,
                    "face {face} texel ({x}, {y}) lands at ({px}, {py})"
                );
                assert!((0.0..=1.0).contains(&ndc.z));
            }
        }
    }

    #[test]
    fn a_face_frame_moves_the_camera_and_keeps_the_lights() {
        let mut main: FrameUniform = bytemuck::Zeroable::zeroed();
        main.params = [3, 7, 0, 1 | 2 | 4];
        main.clusters = [16, 9, 24, 40];
        main.lights[1].color_intensity = [1.0, 0.5, 0.25, 2.0];
        let f = face_frame(&main, 4, Vec3::new(1.0, 2.0, 3.0), 64, (0.1, 50.0));
        assert_eq!(f.params, [3, 0, 0, 2], "lit, headlight kept, not sRGB, not HDR");
        assert_eq!(f.clusters[3], 0);
        assert_eq!(f.camera_pos[..3], [1.0, 2.0, 3.0]);
        assert_eq!(f.layers[0].eye[..3], [1.0, 2.0, 3.0]);
        assert_eq!(f.lights[1].color_intensity, main.lights[1].color_intensity);
        assert_eq!(f.viewport[..2], [64.0, 64.0]);
    }
}
