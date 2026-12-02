//! X3D `GaussianSplats` drawn as 3D Gaussian splats (S6 rung D0): projected covariance, sorted back to
//! front on the CPU every frame, blended premultiplied "over". See `shaders/gauss.wgsl` for the maths.
//!
//! Clouds marked `additive` (gravity clouds, or `MetadataString draw "additive"`) are left to
//! [`crate::splats::Splats`], which draws them as glowing points.
//!
//! Colour: 3DGS renderers blend display-referred colours (0.5 + C0 × SH DC) as they are. On a plain
//! 8-bit target this does the same. On an HDR or sRGB target the colour is first converted to linear,
//! so partly covered pixels blend in linear light there: a stated difference, not a bug.

use bytemuck::{Pod, Zeroable};
use x3d_scene::{Scene, SplatCloud};

use crate::camera::OrbitCamera;
use crate::renderer::DEPTH_FORMAT;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct G {
    mv: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    vp: [f32; 4],
    flags: [f32; 4],
}

#[derive(Debug)]
struct Cloud {
    node: u32,
    model: glam::Mat4,
    centres: Vec<glam::Vec3>,
    keys: Vec<(f32, u32)>,
    uniform: wgpu::Buffer,
    order: wgpu::Buffer,
    group: wgpu::BindGroup,
}

/// The 3DGS draw of a scene's (non-additive) GaussianSplats.
#[derive(Debug)]
pub struct Gauss {
    layout: wgpu::BindGroupLayout,
    shader: wgpu::ShaderModule,
    pipeline: Option<(wgpu::TextureFormat, u32, wgpu::RenderPipeline)>,
    clouds: Vec<Cloud>,
    /// Clouds back to front (by the view depth of their centre), drawn in this order.
    draw_order: Vec<usize>,
    /// Sort the splats and the clouds each frame (on by default). Off is the "no sort" control of the S6 witness.
    pub sort: bool,
}

impl Gauss {
    /// `None` where the vertex stage cannot read storage buffers (WebGL2).
    pub fn new(device: &wgpu::Device) -> Option<Self> {
        // WebGL2 reports 0 storage buffers per stage.
        if device.limits().max_storage_buffers_per_shader_stage < 2 {
            return None;
        }
        let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/gauss.wgsl"));
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gaussian splats"),
            entries: &[entry(0, wgpu::BufferBindingType::Uniform), entry(1, ro), entry(2, ro)],
        });
        Some(Self { layout, shader, pipeline: None, clouds: Vec::new(), draw_order: Vec::new(), sort: true })
    }

    pub fn set_scene(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &Scene) {
        self.clouds = scene
            .splats
            .iter()
            .filter(|s| !s.additive && !s.position.is_empty())
            .map(|s| self.cloud(device, queue, scene, s))
            .collect();
        self.draw_order = (0..self.clouds.len()).collect();
    }

    fn cloud(&self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &Scene, s: &SplatCloud) -> Cloud {
        let n = s.position.len();
        let mut data: Vec<[f32; 4]> = Vec::with_capacity(4 * n);
        for i in 0..n {
            let d = s.display.get(i).copied().unwrap_or([1.0; 4]);
            data.push(s.position[i].extend(d[3]).into());
            data.push(s.rotation.get(i).copied().unwrap_or([0.0, 0.0, 0.0, 1.0]));
            data.push(s.scale.get(i).copied().unwrap_or(glam::Vec3::ONE).extend(0.0).into());
            data.push([d[0], d[1], d[2], 0.0]);
        }
        let buffer = |label, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16) as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let splats = buffer("gaussian splats", data.len() * 16, wgpu::BufferUsages::STORAGE);
        queue.write_buffer(&splats, 0, bytemuck::cast_slice(&data));
        let order = buffer("gaussian splat order", n * 4, wgpu::BufferUsages::STORAGE);
        let initial: Vec<u32> = (0..n as u32).collect();
        queue.write_buffer(&order, 0, bytemuck::cast_slice(&initial));
        let uniform = buffer("gaussian splat uniform", size_of::<G>(), wgpu::BufferUsages::UNIFORM);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gaussian splats"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: splats.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: order.as_entire_binding() },
            ],
        });
        Cloud {
            node: s.node,
            model: scene.nodes[s.node as usize].world,
            centres: s.position.clone(),
            keys: Vec::with_capacity(n),
            uniform,
            order,
            group,
        }
    }

    /// Splats drawn this way.
    pub fn count(&self) -> u32 {
        self.clouds.iter().map(|c| c.centres.len() as u32).sum()
    }

    /// Put each cloud where its transform node is now.
    pub fn follow(&mut self, scene: &Scene) {
        for c in &mut self.clouds {
            if let Some(n) = scene.nodes.get(c.node as usize) {
                c.model = n.world;
            }
        }
    }

    /// Sort, upload the camera; called once a frame before the scene pass.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &OrbitCamera,
        size: (u32, u32),
        target: (wgpu::TextureFormat, u32),
        hdr: bool,
    ) {
        if self.clouds.is_empty() {
            return;
        }
        let aspect = size.0 as f32 / size.1.max(1) as f32;
        let proj = camera.projection(aspect);
        let linear = hdr || target.0.is_srgb();
        let mut depths = Vec::with_capacity(self.clouds.len());
        for c in &mut self.clouds {
            let mv = camera.view() * c.model;
            if self.sort {
                // Back to front: the most negative view-space z first.
                let row = mv.row(2);
                c.keys.clear();
                c.keys.extend(c.centres.iter().enumerate().map(|(i, p)| (row.truncate().dot(*p) + row.w, i as u32)));
                c.keys.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let order: Vec<u32> = c.keys.iter().map(|k| k.1).collect();
                queue.write_buffer(&c.order, 0, bytemuck::cast_slice(&order));
            }
            let u = G {
                mv: mv.to_cols_array_2d(),
                proj: proj.to_cols_array_2d(),
                vp: [
                    size.0 as f32,
                    size.1 as f32,
                    proj.x_axis.x * size.0 as f32 / 2.0,
                    proj.y_axis.y * size.1 as f32 / 2.0,
                ],
                flags: [if linear { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
            };
            queue.write_buffer(&c.uniform, 0, bytemuck::bytes_of(&u));
            let centre = c.centres.iter().fold(glam::Vec3::ZERO, |a, p| a + *p) / c.centres.len().max(1) as f32;
            depths.push(mv.transform_point3(centre).z);
        }
        if self.sort {
            // Transparent shapes back to front, as browsers sort them: farthest (most negative z) first.
            self.draw_order.sort_by(|&a, &b| depths[a].total_cmp(&depths[b]));
        }
        let (format, samples) = target;
        if self.pipeline.as_ref().is_some_and(|(f, s, _)| *f == format && *s == samples) {
            return;
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gaussian splats"),
            bind_group_layouts: &[Some(&self.layout)],
            immediate_size: 0,
        });
        let over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gaussian splats"),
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
        self.pipeline = Some((format, samples, pipeline));
    }

    /// Draw into the scene pass, after the opaque geometry; returns the draw calls.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) -> u32 {
        let Some((_, _, pipeline)) = &self.pipeline else { return 0 };
        for c in self.draw_order.iter().map(|&i| &self.clouds[i]) {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &c.group, &[]);
            pass.draw(0..6, 0..c.centres.len() as u32);
        }
        self.clouds.len() as u32
    }
}
