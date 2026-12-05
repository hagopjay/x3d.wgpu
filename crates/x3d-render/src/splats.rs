//! X3D `GaussianSplats` on the GPU: the additive (glow) draw of gravity clouds and clouds that ask for it
//! (the others are drawn as 3D Gaussians by `gauss::Gauss`), and (when the
//! node carries masses) an all-pairs gravity step over the same storage
//! buffers. Needs compute and storage buffers, so it is off on WebGL2.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::{Pod, Zeroable};
use x3d_scene::{Scene, SplatCloud};

use crate::camera::OrbitCamera;
use crate::renderer::DEPTH_FORMAT;

/// Bodies in one force dispatch: 4096 of 16 bytes is the 64 KiB every WebGPU device can bind as a uniform.
const TILE: u32 = 4096;
const TILE_BYTES: u64 = TILE as u64 * 16;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct U {
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    sim: [f32; 4],
    look: [f32; 4],
    px: [f32; 4],
    n: [u32; 4],
}

#[derive(Debug)]
struct Cloud {
    node: u32,
    /// Drawn here (glow); the others are drawn by `gauss::Gauss`.
    additive: bool,
    count: u32,
    softening: f32,
    stretch: [f32; 3],
    gravity: bool,
    model: glam::Mat4,
    uniform: wgpu::Buffer,
    x: wgpu::Buffer,
    v: wgpu::Buffer,
    sim: wgpu::BindGroup,
    pull: wgpu::BindGroup,
    tiles: wgpu::BindGroup,
    draw: wgpu::BindGroup,
    /// Accelerations match the positions.
    fresh: bool,
}

/// A copy of positions (and masses) and velocities on its way to the CPU.
#[derive(Debug)]
struct Pending {
    buffer: wgpu::Buffer,
    bytes: u64,
    state: Arc<AtomicU8>,
}

#[derive(Debug)]
pub struct Splats {
    sim_layout: wgpu::BindGroupLayout,
    force_layout: wgpu::BindGroupLayout,
    tile_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    force: wgpu::ComputePipeline,
    kick_drift: wgpu::ComputePipeline,
    kick: wgpu::ComputePipeline,
    shader: wgpu::ShaderModule,
    pipeline: Option<(wgpu::TextureFormat, u32, wgpu::RenderPipeline)>,
    clouds: Vec<Cloud>,
    pending: Option<Pending>,
    /// Brightness of every splat, and the smallest size drawn, in pixels.
    pub brightness: f32,
    pub min_px: f32,
}

impl Splats {
    /// `None` where the GPU cannot run it.
    pub fn new(device: &wgpu::Device) -> Option<Self> {
        let l = device.limits();
        if l.max_compute_workgroup_size_x < 64 || l.max_storage_buffers_per_shader_stage < 3 {
            return None;
        }
        let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/splats.wgsl"));
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        use wgpu::{BufferBindingType as B, ShaderStages as S};
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        let rw = B::Storage { read_only: false };
        let ro = B::Storage { read_only: true };
        let sim_layout = layout(
            "splat gravity",
            &[
                entry(0, S::COMPUTE, B::Uniform),
                entry(1, S::COMPUTE, rw),
                entry(2, S::COMPUTE, rw),
                entry(3, S::COMPUTE, rw),
            ],
        );
        // Positions read only, accelerations written: the shape a GPU can cache.
        let force_layout = layout(
            "splat force",
            &[entry(0, S::COMPUTE, B::Uniform), entry(3, S::COMPUTE, rw), entry(4, S::COMPUTE, ro)],
        );
        let dynamic = |binding, size: u64| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: S::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: B::Uniform,
                has_dynamic_offset: true,
                min_binding_size: std::num::NonZeroU64::new(size),
            },
            count: None,
        };
        let tile_layout = layout("splat tile", &[dynamic(0, TILE_BYTES), dynamic(1, 16)]);
        let draw_layout = layout(
            "splat draw",
            &[
                entry(0, S::VERTEX_FRAGMENT, B::Uniform),
                entry(4, S::VERTEX, ro),
                entry(5, S::VERTEX, ro),
                entry(6, S::VERTEX, ro),
            ],
        );
        let compute = |entry: &str, groups: &[Option<&wgpu::BindGroupLayout>]| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: groups,
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (force, kick_drift, kick) = (
            compute("force", &[Some(&force_layout), Some(&tile_layout)]),
            compute("kick_drift", &[Some(&sim_layout)]),
            compute("kick", &[Some(&sim_layout)]),
        );
        Some(Self {
            sim_layout,
            force_layout,
            tile_layout,
            draw_layout,
            force,
            kick_drift,
            kick,
            shader,
            pipeline: None,
            clouds: Vec::new(),
            pending: None,
            brightness: 1.0,
            min_px: 0.7,
        })
    }

    pub fn set_scene(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &Scene) {
        self.pending = None;
        let cap = (device.limits().max_storage_buffer_binding_size / 32) as usize;
        self.clouds = scene.splats.iter().map(|s| self.cloud(device, queue, scene, s, cap)).collect();
    }

    fn cloud(&self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &Scene, s: &SplatCloud, cap: usize) -> Cloud {
        let n = s.position.len().min(cap);
        let storage = |label, data: &[[f32; 4]], usage| {
            let b = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (data.len().max(1) * 16) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | usage,
                mapped_at_creation: false,
            });
            queue.write_buffer(&b, 0, bytemuck::cast_slice(data));
            b
        };
        let none = wgpu::BufferUsages::empty();
        let src = wgpu::BufferUsages::COPY_SRC;
        let gravity = s.mass.len() >= n && n > 0;
        let at = |list: &[glam::Vec3], i: usize| list.get(i).copied().unwrap_or(glam::Vec3::ZERO);
        let mut xs: Vec<[f32; 4]> =
            (0..n).map(|i| s.position[i].extend(s.mass.get(i).copied().unwrap_or(0.0)).into()).collect();
        // Whole tiles: the padding has no mass, so it pulls on nothing.
        xs.resize(xs.len().next_multiple_of(TILE as usize), [0.0; 4]);
        let vs: Vec<[f32; 4]> = (0..n).map(|i| at(&s.velocity, i).extend(0.0).into()).collect();
        let looks: Vec<[f32; 4]> = (0..n).flat_map(|i| [s.color[i], s.axis[i]]).collect();
        let (x, v) =
            (storage("splat positions", &xs, src | wgpu::BufferUsages::UNIFORM), storage("splat velocities", &vs, src));
        let a = storage("splat accelerations", &vec![[0.0; 4]; n], none);
        let look = storage("splat looks", &looks, none);
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splat uniform"),
            size: size_of::<U>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = |layout, buffers: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = (buffers.iter())
                .map(|(binding, b)| wgpu::BindGroupEntry { binding: *binding, resource: b.as_entire_binding() })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("splats"), layout, entries: &entries })
        };
        let sim = group(&self.sim_layout, &[(0, &uniform), (1, &x), (2, &v), (3, &a)]);
        let firsts: Vec<[u32; 4]> =
            (0..xs.len() as u32 / TILE).flat_map(|t| std::iter::repeat_n([t, 0, 0, 0], 16)).collect();
        let bases = storage("splat tile numbers", bytemuck::cast_slice(&firsts), wgpu::BufferUsages::UNIFORM);
        let sized = |buffer, size| {
            let size = std::num::NonZeroU64::new(size);
            wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 0, size })
        };
        let tiles = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("splat tiles"),
            layout: &self.tile_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sized(&x, TILE_BYTES) },
                wgpu::BindGroupEntry { binding: 1, resource: sized(&bases, 16) },
            ],
        });
        let pull = group(&self.force_layout, &[(0, &uniform), (3, &a), (4, &x)]);
        let draw = group(&self.draw_layout, &[(0, &uniform), (4, &x), (5, &v), (6, &look)]);
        Cloud {
            node: s.node,
            additive: s.additive,
            count: n as u32,
            softening: s.softening,
            stretch: s.stretch,
            gravity,
            model: scene.nodes[s.node as usize].world,
            uniform,
            x,
            v,
            sim,
            pull,
            tiles,
            draw,
            fresh: false,
        }
    }

    pub fn count(&self) -> u32 {
        self.clouds.iter().map(|c| c.count).sum()
    }

    /// Bodies that gravity moves.
    pub fn bodies(&self) -> u32 {
        self.clouds.iter().filter(|c| c.gravity).map(|c| c.count).sum()
    }

    /// Take `steps` leapfrog steps (kick, drift, kick) of `dt` with G = 1. Each cloud pulls only on itself.
    pub fn step(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, dt: f32, steps: u32) {
        for c in self.clouds.iter_mut().filter(|c| c.gravity) {
            let eps2 = c.softening * c.softening;
            queue.write_buffer(&c.uniform, 128, bytemuck::bytes_of(&[dt, eps2, 1.0f32, self.min_px]));
            queue.write_buffer(&c.uniform, 176, bytemuck::bytes_of(&[c.count, 0, 0, 0]));
            let groups = c.count.div_ceil(64);
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("splat gravity") });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("splat gravity"),
                    timestamp_writes: None,
                });
                let mut run = |p: &wgpu::ComputePipeline| {
                    pass.set_pipeline(p);
                    if std::ptr::eq(p, &self.force) {
                        pass.set_bind_group(0, &c.pull, &[]);
                        for t in 0..c.count.div_ceil(TILE) {
                            pass.set_bind_group(1, &c.tiles, &[t * TILE * 16, t * 256]);
                            pass.dispatch_workgroups(groups, 1, 1);
                        }
                    } else {
                        pass.set_bind_group(0, &c.sim, &[]);
                        pass.dispatch_workgroups(groups, 1, 1);
                    }
                };
                if !std::mem::replace(&mut c.fresh, true) {
                    run(&self.force);
                }
                for _ in 0..steps {
                    run(&self.kick_drift);
                    run(&self.force);
                    run(&self.kick);
                }
            }
            queue.submit([encoder.finish()]);
        }
    }

    /// Start copying the first gravity cloud's positions (xyz, mass) and velocities to the CPU.
    pub fn request(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if self.pending.is_some() {
            return false;
        }
        let Some(c) = self.clouds.iter().find(|c| c.gravity) else { return false };
        let half = u64::from(c.count) * 16;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splat readback"),
            size: half * 2,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&c.x, 0, &buffer, 0, half);
        encoder.copy_buffer_to_buffer(&c.v, 0, &buffer, half, half);
        queue.submit([encoder.finish()]);
        let state = Arc::new(AtomicU8::new(0));
        let done = state.clone();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            done.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release);
        });
        self.pending = Some(Pending { buffer, bytes: half * 2, state });
        true
    }

    /// The copy asked for with [`Splats::request`], once it has arrived: positions then velocities, 4 floats each.
    pub fn poll(&mut self) -> Option<Vec<f32>> {
        let state = self.pending.as_ref()?.state.load(Ordering::Acquire);
        if state == 0 {
            return None;
        }
        let p = self.pending.take()?;
        if state == 2 {
            return Some(Vec::new());
        }
        let view = p.buffer.slice(..p.bytes).get_mapped_range().ok()?;
        let out = bytemuck::cast_slice(&view).to_vec();
        Some(out)
    }

    /// Put each cloud where its transform node is now.
    pub fn follow(&mut self, scene: &Scene) {
        for c in &mut self.clouds {
            if let Some(n) = scene.nodes.get(c.node as usize) {
                c.model = n.world;
            }
        }
    }

    /// Upload the camera; called once a frame.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &OrbitCamera,
        size: (u32, u32),
        target: (wgpu::TextureFormat, u32),
    ) {
        if self.clouds.is_empty() {
            return;
        }
        let aspect = size.0 as f32 / size.1.max(1) as f32;
        let proj = camera.projection(aspect);
        for c in &mut self.clouds {
            let u = U {
                view: (camera.view() * c.model).to_cols_array_2d(),
                proj: proj.to_cols_array_2d(),
                sim: [0.0, c.softening * c.softening, 1.0, self.min_px],
                look: [self.brightness, c.stretch[0], c.stretch[1], c.stretch[2]],
                px: [proj.y_axis.y * size.1 as f32 / 2.0, c.model.x_axis.truncate().length(), 0.0, 0.0],
                n: [c.count, 0, 0, 0],
            };
            queue.write_buffer(&c.uniform, 0, bytemuck::bytes_of(&u));
        }
        let (format, samples) = target;
        if self.pipeline.as_ref().is_some_and(|(f, s, _)| *f == format && *s == samples) {
            return;
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splat draw"),
            bind_group_layouts: &[Some(&self.draw_layout)],
            immediate_size: 0,
        });
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("splats"),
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
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &self.shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState { color: add, alpha: add }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        self.pipeline = Some((format, samples, pipeline));
    }

    /// Draw into the scene pass; returns the draw calls.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) -> u32 {
        let Some((_, _, pipeline)) = &self.pipeline else { return 0 };
        let mut calls = 0;
        for c in self.clouds.iter().filter(|c| c.additive) {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &c.draw, &[]);
            pass.draw(0..6, 0..c.count);
            calls += 1;
        }
        calls
    }
}
