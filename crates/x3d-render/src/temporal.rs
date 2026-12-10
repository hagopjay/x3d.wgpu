//! Temporal anti-aliasing (TAA) and ground-truth ambient occlusion (GTAO): two compute passes
//! between the scene and `post` (bloom, tone mapping), on the HDR path only.
//!
//! 🎨 **TAA.** Each frame the projection moves by a sub-pixel offset (a Halton 2,3 sequence), so
//! sixteen frames sample sixteen points inside every pixel. The resolve pass reprojects last frame's
//! result with the depth buffer and the two cameras, clips it to the colour range of this frame's
//! 3×3 neighbourhood (so ghosts of moved things are rejected) and blends 10 % of the new frame in.
//! Edges, thin lines, splats and specular highlights stop shimmering. Motion comes from the camera
//! and depth only: an object that moves on its own is held by the clip, not reprojected.
//!
//! 🎨 **GTAO** (Jimenez et al. 2016). For each pixel, three slices through the depth buffer find
//! the highest horizon on each side and integrate the visible arc against the cosine lobe of the
//! normal (rebuilt from depth). The slice angles turn every frame, so TAA averages the noise away;
//! a small depth-aware blur cleans what is left. It darkens creases and contact points, the cue
//! that grounds objects. It multiplies the lit colour (as screen-space AO in most engines does),
//! not only the ambient term.
//!
//! The shaders are in `shaders/temporal.wgsl`.

use glam::{Mat4, Vec2};

const HISTORY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    inv_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    jitter: [f32; 4],
    ao: [f32; 4],
    taa: [f32; 4],
}

#[derive(Debug)]
struct Sized {
    size: (u32, u32),
    ao: wgpu::TextureView,
    history: [(wgpu::Texture, wgpu::TextureView); 2],
}

/// What one frame of the temporal passes needs from the renderer.
#[derive(Debug, Clone, Copy)]
pub struct FrameIn {
    /// Unjittered projection and view.
    pub proj: Mat4,
    pub view: Mat4,
    pub size: (u32, u32),
    pub taa: bool,
    /// AO strength (0 = off) and radius in scene units.
    pub ao: f32,
    pub ao_radius: f32,
}

#[derive(Debug)]
pub struct Temporal {
    gtao: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    samples: u32,
    sized: Option<Sized>,
    /// Frames since the history was (re)started.
    frame: u32,
    /// Which history texture the last frame wrote.
    current: usize,
    prev_view_proj: Mat4,
    history_valid: bool,
    was_taa: bool,
}

/// Halton low-discrepancy sequence, base `b`, index `i` ≥ 1.
fn halton(mut i: u32, b: u32) -> f32 {
    let (mut f, mut r) = (1.0, 0.0);
    while i > 0 {
        f /= b as f32;
        r += f * (i % b) as f32;
        i /= b;
    }
    r
}

impl Temporal {
    /// `samples`: the scene pass's MSAA count (its depth buffer is read at sample 0).
    pub fn new(device: &wgpu::Device, samples: u32) -> Self {
        let depth_type = if samples > 1 { "texture_depth_multisampled_2d" } else { "texture_depth_2d" };
        let source = include_str!("shaders/temporal.wgsl").replace("DEPTH_TYPE", depth_type);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("temporal"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None, // each entry point gets a layout of only the bindings it uses
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            gtao: pipeline("gtao"),
            resolve: pipeline("resolve"),
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("temporal uniform"),
                size: std::mem::size_of::<Uniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("history"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                ..Default::default()
            }),
            samples,
            sized: None,
            frame: 0,
            current: 0,
            prev_view_proj: Mat4::IDENTITY,
            history_valid: false,
            was_taa: false,
        }
    }

    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// Forget the history (a new scene, a cut): the next frame starts fresh.
    pub fn reset(&mut self) {
        self.history_valid = false;
        self.frame = 0;
    }

    /// This frame's jitter in NDC (zero when TAA is off). Apply it as
    /// `Mat4::from_translation(jitter.extend(0.0)) * projection`.
    pub fn jitter(&self, taa: bool, size: (u32, u32)) -> Vec2 {
        if !taa {
            return Vec2::ZERO;
        }
        let i = self.frame % 16 + 1;
        let j = Vec2::new(halton(i, 2), halton(i, 3)) - 0.5;
        j * 2.0 / Vec2::new(size.0.max(1) as f32, size.1.max(1) as f32)
    }

    fn ensure(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self.sized.as_ref().is_some_and(|s| s.size == size) {
            return;
        }
        let texture = |label, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let rw = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let ao = texture("gtao", wgpu::TextureFormat::R32Float, rw).create_view(&Default::default());
        let hist = || {
            let t = texture("taa history", HISTORY_FORMAT, rw | wgpu::TextureUsages::COPY_SRC);
            let v = t.create_view(&Default::default());
            (t, v)
        };
        self.sized = Some(Sized { size, ao, history: [hist(), hist()] });
        self.reset();
    }

    /// Run GTAO (if on) and the resolve, then copy the result back into `scene` (the resolved HDR
    /// colour, which `post` reads next).
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        scene: &wgpu::Texture,
        scene_view: &wgpu::TextureView,
        f: &FrameIn,
    ) {
        self.ensure(device, f.size);
        if f.taa != self.was_taa {
            self.reset();
            self.was_taa = f.taa;
        }
        let jitter = self.jitter(f.taa, f.size);
        let view_proj = f.proj * f.view;
        let max_px = 0.12 * f.size.1 as f32;
        let u = Uniform {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            prev_view_proj: if self.history_valid { self.prev_view_proj } else { view_proj }.to_cols_array_2d(),
            proj: f.proj.to_cols_array_2d(),
            inv_proj: f.proj.inverse().to_cols_array_2d(),
            jitter: [jitter.x, jitter.y, f.size.0 as f32, f.size.1 as f32],
            ao: [f.ao.max(0.0), f.ao_radius.max(1e-4), (self.frame % 64) as f32, max_px],
            taa: [
                f32::from(u8::from(f.taa)),
                f32::from(u8::from(self.history_valid)),
                if self.frame < 8 { 1.0 / (self.frame as f32 + 1.0) } else { 0.1 },
                0.0,
            ],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let s = self.sized.as_ref().expect("ensured");
        let next = 1 - self.current;
        let groups = (f.size.0.div_ceil(8), f.size.1.div_ceil(8));
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let mut pass = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("temporal"), timestamp_writes: None });
        if f.ao > 0.0 {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gtao"),
                layout: &self.gtao.get_bind_group_layout(0),
                entries: &[
                    entry(0, self.uniform.as_entire_binding()),
                    entry(1, wgpu::BindingResource::TextureView(depth)),
                    entry(2, wgpu::BindingResource::TextureView(&s.ao)),
                ],
            });
            pass.set_pipeline(&self.gtao);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        }
        // Unused inputs (history with TAA off, AO with AO off) are bound anyway and not read.
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("taa resolve"),
            layout: &self.resolve.get_bind_group_layout(0),
            entries: &[
                entry(0, self.uniform.as_entire_binding()),
                entry(1, wgpu::BindingResource::TextureView(depth)),
                entry(3, wgpu::BindingResource::TextureView(scene_view)),
                entry(4, wgpu::BindingResource::TextureView(&s.history[self.current].1)),
                entry(5, wgpu::BindingResource::Sampler(&self.sampler)),
                entry(6, wgpu::BindingResource::TextureView(&s.ao)),
                entry(7, wgpu::BindingResource::TextureView(&s.history[next].1)),
            ],
        });
        pass.set_pipeline(&self.resolve);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
        drop(pass);
        encoder.copy_texture_to_texture(
            s.history[next].0.as_image_copy(),
            scene.as_image_copy(),
            wgpu::Extent3d { width: f.size.0, height: f.size.1, depth_or_array_layers: 1 },
        );
        self.current = next;
        self.prev_view_proj = view_proj;
        self.history_valid = f.taa;
        self.frame = self.frame.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halton_points_fill_the_pixel() {
        let pts: Vec<Vec2> = (1..=16).map(|i| Vec2::new(halton(i, 2), halton(i, 3))).collect();
        assert!(pts.iter().all(|p| p.x > 0.0 && p.x < 1.0 && p.y > 0.0 && p.y < 1.0));
        // Every quadrant of the pixel gets samples.
        for (qx, qy) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let n = pts.iter().filter(|p| (p.x >= 0.5) == (qx == 1) && (p.y >= 0.5) == (qy == 1)).count();
            assert!(n >= 3, "quadrant {qx},{qy}: {n}");
        }
    }
}
