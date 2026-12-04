//! Spatial Glass: frosted, refracting UI panels and their text, drawn after the
//! scene and before bloom and tone mapping. The scene is copied as a backdrop,
//! blurred into a five-level dual-Kawase pyramid, and every panel is one
//! instanced quad whose fragment shader works out a rounded box exactly (an SDF)
//! and samples the pyramid at its own roughness. Panels depth-test against the
//! scene, so a hand in front of the glass stays in front of it.
//!
//! The page supplies the instances: 28 floats a panel, 20 a text quad, the same
//! layout its WebGL2 renderer uses, so the two engines can be compared.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::camera::OrbitCamera;
use crate::post::HDR_FORMAT;
use crate::renderer::DEPTH_FORMAT;

pub const PANEL_FLOATS: usize = 28;
pub const TEXT_FLOATS: usize = 20;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct U {
    vp: [[f32; 4]; 4],
    eye: [f32; 4],
    res: [f32; 4],
    rim: [f32; 4],
    glow: [f32; 4],
    f0: [f32; 4],
    f1: [f32; 4],
}

#[derive(Debug)]
struct Sized {
    size: (u32, u32),
    backdrop: wgpu::Texture,
    down: Vec<(wgpu::TextureView, wgpu::BindGroup)>,
    up: Vec<(wgpu::TextureView, wgpu::BindGroup)>,
    from_backdrop: wgpu::BindGroup,
    panels: wgpu::BindGroup,
}

#[derive(Debug)]
pub struct Glass {
    layout0: wgpu::BindGroupLayout,
    one_tex: wgpu::BindGroupLayout,
    five_tex: wgpu::BindGroupLayout,
    group0: wgpu::BindGroup,
    uniform: wgpu::Buffer,
    _sampler: wgpu::Sampler,
    down: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
    panel: Option<(wgpu::RenderPipeline, u32)>,
    text: Option<(wgpu::RenderPipeline, u32)>,
    shader: wgpu::ShaderModule,
    quad: wgpu::Buffer,
    panels: Option<(wgpu::Buffer, u32)>,
    texts: Option<(wgpu::Buffer, u32)>,
    atlas: Option<(wgpu::Texture, wgpu::BindGroup)>,
    sized: Option<Sized>,
    pub rim: [f32; 3],
    pub glow: [f32; 3],
    pub fingers: [[f32; 4]; 2],
}

impl Glass {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/glass.wgsl"));
        let tex = |b| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("glass frame"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let one_tex = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("glass one"),
            entries: &[tex(0)],
        });
        let five_tex = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("glass five"),
            entries: &[tex(0), tex(1), tex(2), tex(3), tex(4)],
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("glass uniform"),
            size: std::mem::size_of::<U>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("glass"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let group0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glass frame"),
            layout: &layout0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        let blur = |entry: &str| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(&layout0), Some(&one_tex)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("tri"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &[Some(HDR_FORMAT.into())],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::util::DeviceExt;
        let quad = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glass quad"),
            contents: bytemuck::cast_slice(&[0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
            usage: wgpu::BufferUsages::VERTEX,
        });
        Self {
            down: blur("down"),
            up: blur("up"),
            layout0,
            one_tex,
            five_tex,
            group0,
            uniform,
            _sampler: sampler,
            panel: None,
            text: None,
            shader,
            quad,
            panels: None,
            texts: None,
            atlas: None,
            sized: None,
            rim: [0.8, 0.85, 0.9],
            glow: [0.5, 0.8, 1.0],
            fingers: [[0.0; 4]; 2],
        }
    }

    /// Anything to draw this frame?
    pub fn active(&self) -> bool {
        self.panels.as_ref().is_some_and(|p| p.1 > 0) || self.texts.as_ref().is_some_and(|t| t.1 > 0)
    }

    fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: &mut Option<(wgpu::Buffer, u32)>,
        data: &[f32],
        stride: usize,
    ) {
        let n = (data.len() / stride) as u32;
        let bytes = (data.len() * 4) as u64;
        let fits = slot.as_ref().is_some_and(|(b, _)| b.size() >= bytes);
        if !fits && bytes > 0 {
            *slot = Some((
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("glass instances"),
                    size: bytes.next_power_of_two(),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                0,
            ));
        }
        if let Some((b, count)) = slot {
            if bytes > 0 {
                queue.write_buffer(b, 0, bytemuck::cast_slice(&data[..n as usize * stride]));
            }
            *count = n;
        }
    }
    pub fn set_panels(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[f32]) {
        Self::upload(device, queue, &mut self.panels, data, PANEL_FLOATS);
    }
    pub fn set_texts(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[f32]) {
        Self::upload(device, queue, &mut self.texts, data, TEXT_FLOATS);
    }

    /// The text atlas, RGBA8 with straight alpha, one call per mip level (level 0 first, which also sizes it).
    #[allow(clippy::too_many_arguments)]
    pub fn set_atlas(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        w: u32,
        h: u32,
        level: u32,
        levels: u32,
        rgba: &[u8],
    ) {
        if level == 0 {
            let t = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("glass atlas"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: levels.max(1),
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = t.create_view(&Default::default());
            let g = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("glass atlas"),
                layout: &self.one_tex,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }],
            });
            self.atlas = Some((t, g));
        }
        let Some((t, _)) = &self.atlas else { return };
        if level >= t.mip_level_count() || rgba.len() < (w * h * 4) as usize {
            return;
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: t,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
    }

    fn pipelines(&mut self, device: &wgpu::Device, samples: u32) {
        if self.panel.as_ref().is_some_and(|p| p.1 == samples) {
            return;
        }
        let make = |vs: &str, fs: &str, second: &wgpu::BindGroupLayout, vecs: u64| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(fs),
                bind_group_layouts: &[Some(&self.layout0), Some(second)],
                immediate_size: 0,
            });
            let attrs: Vec<wgpu::VertexAttribute> = (0..vecs)
                .map(|i| wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: i * 16,
                    shader_location: i as u32 + 1,
                })
                .collect();
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some(vs),
                    buffers: &[
                        Some(wgpu::VertexBufferLayout {
                            array_stride: 8,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &[wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x2,
                                offset: 0,
                                shader_location: 0,
                            }],
                        }),
                        Some(wgpu::VertexBufferLayout {
                            array_stride: vecs * 16,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &attrs,
                        }),
                    ],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        };
        self.panel = Some((make("panel_vs", "panel_fs", &self.five_tex, 7), samples));
        self.text = Some((make("text_vs", "text_fs", &self.one_tex, 5), samples));
    }

    fn ensure(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self.sized.as_ref().is_some_and(|s| s.size == size) {
            return;
        }
        let tex = |label, (w, h): (u32, u32), usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage,
                view_formats: &[],
            })
        };
        let backdrop =
            tex("glass backdrop", size, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let one = |v: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("glass src"),
                layout: &self.one_tex,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(v) }],
            })
        };
        let rt = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let mut sizes = Vec::new();
        let (mut w, mut h) = size;
        for _ in 0..5 {
            w = (w / 2).max(1);
            h = (h / 2).max(1);
            sizes.push((w, h));
        }
        let down: Vec<_> = sizes
            .iter()
            .map(|&s| {
                let v = tex("glass down", s, rt).create_view(&Default::default());
                let g = one(&v);
                (v, g)
            })
            .collect();
        let up: Vec<_> = sizes[..4]
            .iter()
            .map(|&s| {
                let v = tex("glass up", s, rt).create_view(&Default::default());
                let g = one(&v);
                (v, g)
            })
            .collect();
        let bview = backdrop.create_view(&Default::default());
        let from_backdrop = one(&bview);
        let panels = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glass panels"),
            layout: &self.five_tex,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&bview) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&up[0].0) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&up[1].0) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&up[2].0) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&up[3].0) },
            ],
        });
        self.sized = Some(Sized { size, backdrop, down, up, from_backdrop, panels });
    }

    /// Record the glass over the scene. `scene` is the resolved HDR scene texture (COPY_SRC); `color` and
    /// `resolve` are the views the scene pass drew into; `depth` is its depth, kept.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &wgpu::Texture,
        (color, resolve): (&wgpu::TextureView, Option<&wgpu::TextureView>),
        depth: &wgpu::TextureView,
        samples: u32,
        camera: &OrbitCamera,
        size: (u32, u32),
        seconds: f32,
    ) {
        self.ensure(device, size);
        self.pipelines(device, samples);
        let aspect = size.0 as f32 / size.1.max(1) as f32;
        let vp: Mat4 = camera.projection(aspect) * camera.view();
        let eye: Vec3 = camera.eye();
        let u = U {
            vp: vp.to_cols_array_2d(),
            eye: [eye.x, eye.y, eye.z, 1.0],
            res: [size.0 as f32, size.1 as f32, seconds, 0.0],
            rim: [self.rim[0], self.rim[1], self.rim[2], 0.0],
            glow: [self.glow[0], self.glow[1], self.glow[2], 0.0],
            f0: self.fingers[0],
            f1: self.fingers[1],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let s = self.sized.as_ref().expect("ensure ran");
        encoder.copy_texture_to_texture(
            scene.as_image_copy(),
            s.backdrop.as_image_copy(),
            wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
        );
        let blit = |encoder: &mut wgpu::CommandEncoder,
                    target: &wgpu::TextureView,
                    pipeline: &wgpu::RenderPipeline,
                    src: &wgpu::BindGroup| {
            let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("glass blur"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            p.set_pipeline(pipeline);
            p.set_bind_group(0, &self.group0, &[]);
            p.set_bind_group(1, src, &[]);
            p.draw(0..3, 0..1);
        };
        let mut src = &s.from_backdrop;
        for d in &s.down {
            blit(encoder, &d.0, &self.down, src);
            src = &d.1;
        }
        for i in (0..4).rev() {
            blit(encoder, &s.up[i].0, &self.up, src);
            src = &s.up[i].1;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("glass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color,
                depth_slice: None,
                resolve_target: resolve,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: if resolve.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store },
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Discard }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.group0, &[]);
        pass.set_vertex_buffer(0, self.quad.slice(..));
        if let (Some((p, _)), Some((b, n))) = (&self.panel, &self.panels)
            && *n > 0
        {
            pass.set_pipeline(p);
            pass.set_bind_group(1, &s.panels, &[]);
            pass.set_vertex_buffer(1, b.slice(..));
            pass.draw(0..4, 0..*n);
        }
        if let (Some((p, _)), Some((b, n)), Some((_, g))) = (&self.text, &self.texts, &self.atlas)
            && *n > 0
        {
            pass.set_pipeline(p);
            pass.set_bind_group(1, g, &[]);
            pass.set_vertex_buffer(1, b.slice(..));
            pass.draw(0..4, 0..*n);
        }
    }
}
