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
    shape: [u32; 4],
    tex: [u32; 4],
    viewport: [f32; 4],
    tex_keys: [[f32; 4]; 2],
    tex_rects: [[f32; 4]; 8],
}

/// The emitter's pieces (the first point of each carrying the running share of length or area in w),
/// then the bounding triangles; and the piece count.
fn shapes(p: &ParticleSystem) -> (Vec<[f32; 4]>, u32) {
    use x3d_scene::EmitterShape as E;
    let (pts, per) = match &p.emitter {
        E::Point => (&[][..], 1),
        E::Polyline(v) => (&v[..], 2),
        E::Surface(v) | E::Volume(v) => (&v[..], 3),
    };
    let pieces = pts.len() / per;
    let weight = |c: &[glam::Vec3]| match per {
        2 => c[0].distance(c[1]),
        _ => (c[1] - c[0]).cross(c[2] - c[0]).length() * 0.5,
    };
    let total: f32 = pts.chunks_exact(per).map(weight).sum::<f32>().max(1e-12);
    let mut out = Vec::with_capacity(pts.len() + p.bounds.len() + 1);
    let mut run = 0.0;
    for c in pts.chunks_exact(per) {
        // Volume emitters sample inside, not by area: every piece the same share (unused).
        run += if matches!(p.emitter, E::Volume(_)) { 1.0 / pieces as f32 } else { weight(c) / total };
        for (k, v) in c.iter().enumerate() {
            out.push(v.extend(if k == 0 { run } else { 0.0 }).into());
        }
    }
    out.extend(p.bounds.iter().map(|v| v.extend(0.0).to_array()));
    if out.is_empty() {
        out.push([0.0; 4]);
    }
    (out, pieces as u32)
}

#[derive(Debug)]
struct System {
    spec: ParticleSystem,
    model: glam::Mat4,
    uniform: wgpu::Buffer,
    sim: wgpu::BindGroup,
    draw: wgpu::BindGroup,
    seeded: bool,
    pieces: u32,
    textured: bool,
}

#[derive(Debug)]
pub struct Particles {
    sim_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    seed: wgpu::ComputePipeline,
    step: wgpu::ComputePipeline,
    shader: wgpu::ShaderModule,
    pipeline: Option<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    sampler: wgpu::Sampler,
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
            &[
                entry(0, S::COMPUTE, B::Uniform),
                entry(1, S::COMPUTE, B::Storage { read_only: false }),
                entry(3, S::COMPUTE, B::Storage { read_only: true }),
            ],
        );
        let draw_layout = layout(
            "particle draw",
            &[
                entry(0, S::VERTEX_FRAGMENT, B::Uniform),
                entry(2, S::VERTEX, B::Storage { read_only: true }),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: S::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: S::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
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
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("particle texture"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            systems: Vec::new(),
            frame: 0,
            dt: 0.0,
            last: None,
        })
    }

    pub fn set_scene(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &Scene) {
        self.last = None;
        self.dt = 0.0;
        let cap = (device.limits().max_storage_buffer_binding_size / 32).min(1 << 21) as u32;
        let white = texture(device, queue, &image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4])));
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
                let (shape_data, pieces) = shapes(&spec);
                use wgpu::util::DeviceExt;
                let shape = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("particle emitter and bounds"),
                    contents: bytemuck::cast_slice(&shape_data),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let picture = spec.texture.as_ref().and_then(|t| {
                    let img = match &t.inline {
                        Some(bytes) => image::load_from_memory(bytes),
                        None => image::open(&t.path),
                    };
                    img.map_err(|e| log::warn!("particle texture {}: {e}", t.path.display())).ok()
                });
                let textured = picture.is_some();
                let view = match picture {
                    Some(img) => texture(device, queue, &img.to_rgba8()),
                    None => white.clone(),
                };
                let sim = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("particle step"),
                    layout: &self.sim_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: state.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: shape.as_entire_binding() },
                    ],
                });
                let draw = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("particle draw"),
                    layout: &self.draw_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: state.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&view) },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    ],
                });
                System {
                    model: scene.nodes[spec.node as usize].world,
                    spec,
                    uniform,
                    sim,
                    draw,
                    seeded: false,
                    pieces,
                    textured,
                }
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
        size: (u32, u32),
    ) {
        if self.systems.is_empty() {
            return;
        }
        let aspect = size.0 as f32 / size.1.max(1) as f32;
        let (w, h) = (size.0.max(1) as f32, size.1.max(1) as f32);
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
            let (mut tex_keys, mut tex_rects) = ([[0.0; 4]; 2], [[0.0; 4]; 8]);
            for (n, (key, rect)) in p.tex_ramp.iter().take(8).enumerate() {
                tex_keys[n / 4][n % 4] = *key;
                tex_rects[n] = rect.to_array();
            }
            let u = U {
                view_proj: (camera.projection(aspect) * view).to_cols_array_2d(),
                model: s.model.to_cols_array_2d(),
                right: inv.x_axis.truncate().extend(p.size.x * scale).into(),
                up: inv.y_axis.truncate().extend(p.size.y * scale).into(),
                emit: p.position.extend(p.speed).into(),
                dir: p.direction.extend(p.cos_cone).into(),
                acc: p.acceleration.extend(p.life).into(),
                wind: p.wind.extend(p.drag).into(),
                sim: [self.dt, 0.0, p.variation, p.life_variation],
                ids: [p.count, self.frame, k as u32 * 7919, p.ramp.len().min(8) as u32],
                color: p.color.extend(p.alpha).into(),
                ramp,
                shape: [
                    match p.emitter {
                        x3d_scene::EmitterShape::Point => 0,
                        x3d_scene::EmitterShape::Polyline(_) => 1,
                        x3d_scene::EmitterShape::Surface(_) => 2,
                        x3d_scene::EmitterShape::Volume(_) => 3,
                    },
                    s.pieces,
                    (p.bounds.len() / 3) as u32,
                    p.geometry.code(),
                ],
                tex: [u32::from(s.textured), p.tex_ramp.len().min(8) as u32, 0, 0],
                viewport: [w, h, 1.0 / w, 1.0 / h],
                tex_keys,
                tex_rects,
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

fn texture(device: &wgpu::Device, queue: &wgpu::Queue, img: &image::RgbaImage) -> wgpu::TextureView {
    let (w, h) = img.dimensions();
    let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
    let t = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("particle texture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        t.as_image_copy(),
        img.as_raw(),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * w), rows_per_image: Some(h) },
        size,
    );
    t.create_view(&Default::default())
}
