//! X3D `ParticleSystem` on the GPU: a compute pass moves the particles, the
//! vertex shader reads the same storage buffer. Needs compute and storage
//! buffers in the vertex stage, so it is off on WebGL2-class GPUs.

use bytemuck::{Pod, Zeroable};
use x3d_scene::{ParticleSystem, Scene};

use crate::camera::OrbitCamera;
use crate::renderer::DEPTH_FORMAT;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct U {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    right: [f32; 4],
    up: [f32; 4],
    emit: [f32; 4],
    dir: [f32; 4],
    acc: [f32; 4],
    wind: [f32; 4],
    sim: [f32; 4],
    ids: [u32; 4],
    color: [f32; 4],
    ramp: [[f32; 4]; 8],
}

#[derive(Debug)]
struct System {
    spec: ParticleSystem,
    model: glam::Mat4,
    uniform: wgpu::Buffer,
    sim: wgpu::BindGroup,
    draw: wgpu::BindGroup,
    seeded: bool,
}

#[derive(Debug)]
pub struct Particles {
    sim_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    seed: wgpu::ComputePipeline,
    step: wgpu::ComputePipeline,
    shader: wgpu::ShaderModule,
    pipeline: Option<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    systems: Vec<System>,
    frame: u32,
    dt: f32,
    last: Option<f64>,
}

impl Particles {
    /// `None` where the GPU cannot run it.
    pub fn new(device: &wgpu::Device) -> Option<Self> {
        let l = device.limits();
        if l.max_compute_workgroup_size_x < 64 || l.max_storage_buffers_per_shader_stage < 1 {
            return None;
        }
        let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/particles.wgsl"));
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
        let sim_layout = layout(
            "particle step",
            &[entry(0, S::COMPUTE, B::Uniform), entry(1, S::COMPUTE, B::Storage { read_only: false })],
        );
        let draw_layout = layout(
            "particle draw",
            &[entry(0, S::VERTEX, B::Uniform), entry(2, S::VERTEX, B::Storage { read_only: true })],
        );
        let sim_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particle step"),
            bind_group_layouts: &[Some(&sim_layout)],
            immediate_size: 0,
        });
        let compute = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&sim_pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (seed, step) = (compute("seed"), compute("step"));
        Some(Self {
            sim_layout,
            draw_layout,
            seed,
            step,
            shader,
            pipeline: None,
            systems: Vec::new(),
            frame: 0,
            dt: 0.0,
            last: None,
        })
    }

    pub fn set_scene(&mut self, device: &wgpu::Device, scene: &Scene) {
        self.last = None;
        self.dt = 0.0;
        let cap = (device.limits().max_storage_buffer_binding_size as u64 / 32).min(1 << 21) as u32;
        self.systems = (scene.particles.iter())
            .map(|p| {
                let mut spec = p.clone();
                spec.count = spec.count.min(cap);
                let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("particle uniform"),
                    size: size_of::<U>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let state = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("particles"),
                    size: u64::from(spec.count.max(1)) * 32,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let group = |layout, binding| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("particles"),
                        layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                            wgpu::BindGroupEntry { binding, resource: state.as_entire_binding() },
                        ],
                    })
                };
                let (sim, draw) = (group(&self.sim_layout, 1), group(&self.draw_layout, 2));
                System { model: scene.nodes[spec.node as usize].world, spec, uniform, sim, draw, seeded: false }
            })
            .collect();
    }

    /// Move the clock to `t` seconds, and the emitters to where their nodes are now.
    pub fn advance(&mut self, scene: &Scene, t: f64) {
        self.dt = self.last.map_or(0.0, |l| (t - l).clamp(0.0, 0.05) as f32);
        self.last = Some(t);
        for s in &mut self.systems {
            s.model = scene.nodes[s.spec.node as usize].world;
        }
    }

    pub fn count(&self) -> u32 {
        self.systems.iter().map(|s| s.spec.count).sum()
    }

    /// Upload this frame's values and record the compute pass.
    pub fn record(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &OrbitCamera,
        aspect: f32,
    ) {
        if self.systems.is_empty() {
            return;
        }
        self.frame = self.frame.wrapping_add(1);
        let view = camera.view();
        let inv = view.inverse();
        for (k, s) in self.systems.iter().enumerate() {
            let p = &s.spec;
            let mut ramp = [[0.0; 4]; 8];
            for (slot, (key, c)) in ramp.iter_mut().zip(&p.ramp) {
                *slot = c.extend(*key).into();
            }
            let scale = s.model.x_axis.truncate().length();
            let u = U {
                view_proj: (camera.projection(aspect) * view).to_cols_array_2d(),
                model: s.model.to_cols_array_2d(),
                right: inv.x_axis.truncate().extend(p.size.x * scale).into(),
                up: inv.y_axis.truncate().extend(p.size.y * scale).into(),
                emit: p.position.extend(p.speed).into(),
                dir: p.direction.extend(p.cos_cone).into(),
                acc: p.acceleration.extend(p.life).into(),
                wind: p.wind.extend(p.drag).into(),
                sim: [self.dt, p.floor.unwrap_or(-1e30), p.variation, p.life_variation],
                ids: [p.count, self.frame, k as u32 * 7919, p.ramp.len().min(8) as u32],
                color: p.color.extend(p.alpha).into(),
                ramp,
            };
            queue.write_buffer(&s.uniform, 0, bytemuck::bytes_of(&u));
        }
        let mut pass = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("particles"), timestamp_writes: None });
        for s in &mut self.systems {
            pass.set_pipeline(if std::mem::replace(&mut s.seeded, true) { &self.step } else { &self.seed });
            pass.set_bind_group(0, &s.sim, &[]);
            pass.dispatch_workgroups(s.spec.count.div_ceil(64), 1, 1);
        }
    }

    pub fn prepare(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat, samples: u32) {
        if self.systems.is_empty() || self.pipeline.as_ref().is_some_and(|(f, _)| *f == format) {
            return;
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particle draw"),
            bind_group_layouts: &[Some(&self.draw_layout)],
            immediate_size: 0,
        });
        let over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("particles"),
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
                    blend: Some(wgpu::BlendState { color: over, alpha: over }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        self.pipeline = Some((format, pipeline));
    }

    /// Draw into the scene pass; returns the draw calls.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) -> u32 {
        let Some((_, pipeline)) = &self.pipeline else { return 0 };
        for s in &self.systems {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &s.draw, &[]);
            pass.draw(0..6, 0..s.spec.count);
        }
        self.systems.len() as u32
    }
}
