//! Large PointSets (LiDAR-style clouds) on the GPU: a compute pass culls each point against the view
//! and, where the points crowd closer than a pixel, keeps a stable random share of them; one indirect
//! draw then puts a round sprite on each kept point, grown by the share it stands in for.
//!
//! A PointSet takes this path when it has at least [`MIN_POINTS`] points, the GPU has compute, and
//! nothing needs the per-draw path: no ComposedShader, Switch, LOD, ClipPlane, transparency or
//! layer other than 0. Its size follows PointProperties in full (`clamp(scale / (a0 + a1·d + a2·d²),
//! min, max)`); without PointProperties a point is 1 px, as X3D's nominal size. ObjectId views leave
//! clouds out (as they do particles).

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use x3d_scene::{Draw, Scene, Topology};

use crate::camera::OrbitCamera;
use crate::renderer::DEPTH_FORMAT;

/// PointSets with fewer points take the ordinary sprite path.
pub const MIN_POINTS: usize = 16_384;

/// The smallest share of a cloud kept far away (so each kept point stands in for at most 64).
const MIN_KEEP: f32 = 1.0 / 64.0;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct U {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    eye: [f32; 4],
    lod: [f32; 4],
    style: [f32; 4],
    att: [f32; 4],
    viewport: [f32; 4],
    color: [f32; 4],
}

#[derive(Debug)]
struct Cloud {
    /// The draw it replaces, and its node; `local` is the draw's matrix under that node.
    source: usize,
    node: u32,
    local: Mat4,
    model: Mat4,
    count: u32,
    spacing: f32,
    style: x3d_scene::PointStyle,
    color: [f32; 4],
    uniform: wgpu::Buffer,
    args: wgpu::Buffer,
    cull: wgpu::BindGroup,
    draw: wgpu::BindGroup,
}

#[derive(Debug)]
pub struct Points {
    cull_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    cull: wgpu::ComputePipeline,
    shader: wgpu::ShaderModule,
    pipeline: Option<((wgpu::TextureFormat, u32), wgpu::RenderPipeline)>,
    clouds: Vec<Cloud>,
    max_points: u64,
}

/// Does `draw` go through the cloud path?
pub fn takes(draw: &Draw) -> bool {
    draw.mesh.topology == Topology::Points
        && draw.mesh.vertices.len() >= MIN_POINTS
        && draw.material.shader.is_none()
        && draw.material.transparency <= 0.0
        && !draw.mesh.rgba_colors
        && draw.switches.is_empty()
        && draw.lod.is_empty()
        && draw.clips.is_empty()
        && draw.layer == 0
}

/// About how far apart neighbouring points are, in the mesh's own units: the largest face of its box
/// shared out among the points (a scan is mostly a surface).
pub fn spacing(mesh: &x3d_scene::Mesh) -> f32 {
    let s = mesh.bounds.size().max(Vec3::splat(1e-6));
    let area = (s.x * s.y).max(s.y * s.z).max(s.x * s.z);
    (area / mesh.vertices.len().max(1) as f32).sqrt()
}

fn pack(c: [f32; 4]) -> f32 {
    let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
    f32::from_bits(b(c[0]) | b(c[1]) << 8 | b(c[2]) << 16 | b(c[3]) << 24)
}

impl Points {
    /// `None` where the GPU cannot run it (no compute, or no storage buffers in the vertex stage).
    pub fn new(device: &wgpu::Device) -> Option<Self> {
        let l = device.limits();
        if l.max_compute_workgroup_size_x < 256 || l.max_storage_buffers_per_shader_stage < 3 {
            return None;
        }
        let common = include_str!("shaders/points_common.wgsl");
        let module = |label, part: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(format!("{common}\n{part}").into()),
            })
        };
        let cull_module = module("point cull", include_str!("shaders/points_cull.wgsl"));
        let shader = module("points", include_str!("shaders/points.wgsl"));
        use wgpu::{BufferBindingType as B, ShaderStages as S};
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        let cull_layout = layout(
            "point cull",
            &[
                entry(0, S::COMPUTE, B::Uniform),
                entry(1, S::COMPUTE, B::Storage { read_only: true }),
                entry(2, S::COMPUTE, B::Storage { read_only: false }),
                entry(3, S::COMPUTE, B::Storage { read_only: false }),
            ],
        );
        let draw_layout = layout(
            "points",
            &[
                entry(0, S::VERTEX, B::Uniform),
                entry(1, S::VERTEX, B::Storage { read_only: true }),
                entry(2, S::VERTEX, B::Storage { read_only: true }),
            ],
        );
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("point cull"),
            bind_group_layouts: &[Some(&cull_layout)],
            immediate_size: 0,
        });
        let cull = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("point cull"),
            layout: Some(&pl),
            module: &cull_module,
            entry_point: Some("cull"),
            compilation_options: Default::default(),
            cache: None,
        });
        Some(Self {
            cull_layout,
            draw_layout,
            cull,
            shader,
            pipeline: None,
            clouds: Vec::new(),
            max_points: l.max_storage_buffer_binding_size / 16,
        })
    }

    /// Take the scene's large PointSets; returns the draws taken (the per-draw path skips them).
    pub fn set_scene(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &Scene) -> Vec<usize> {
        self.clouds.clear();
        let mut taken = Vec::new();
        for (source, d) in scene.draws.iter().enumerate() {
            if !takes(d) {
                continue;
            }
            let n = d.mesh.vertices.len();
            if n as u64 > self.max_points {
                log::warn!("{}: {n} points is past this GPU's storage limit; drawn as sprites", d.mesh.label);
                continue;
            }
            let data: Vec<[f32; 4]> = (d.mesh.vertices.iter())
                .map(|v| {
                    let [x, y, z] = v.position;
                    [x, y, z, pack(v.color)]
                })
                .collect();
            use wgpu::util::DeviceExt;
            let points = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("point cloud"),
                contents: bytemuck::cast_slice(&data),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let visible = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("visible points"),
                size: n as u64 * 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let args = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("point draw args"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("point cloud uniform"),
                size: size_of::<U>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind = |layout, entries: &[(u32, &wgpu::Buffer)]| {
                let entries: Vec<_> = entries
                    .iter()
                    .map(|(b, buf)| wgpu::BindGroupEntry { binding: *b, resource: buf.as_entire_binding() })
                    .collect();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("points"),
                    layout,
                    entries: &entries,
                })
            };
            let cull = bind(&self.cull_layout, &[(0, &uniform), (1, &points), (2, &visible), (3, &args)]);
            let draw = bind(&self.draw_layout, &[(0, &uniform), (1, &points), (2, &visible)]);
            queue.write_buffer(&args, 0, bytemuck::cast_slice(&[6u32, 0, 0, 0]));
            let node_world = scene.nodes[d.node as usize].world;
            let m = &d.material;
            let style =
                m.point.unwrap_or(x3d_scene::PointStyle { scale: 1.0, min: 1.0, max: 1.0, attenuation: Vec3::X });
            let base = if m.unlit { m.emissive } else { m.emissive.max(m.diffuse) };
            self.clouds.push(Cloud {
                source,
                node: d.node,
                local: node_world.inverse() * d.transform,
                model: d.transform,
                count: n as u32,
                spacing: spacing(&d.mesh),
                style,
                color: base.extend(if d.mesh.has_colors { 1.0 } else { 0.0 }).into(),
                uniform,
                args,
                cull,
                draw,
            });
            taken.push(source);
        }
        taken
    }

    /// Clouds follow their Transforms.
    pub fn advance(&mut self, scene: &Scene) {
        for c in &mut self.clouds {
            c.model = scene.nodes[c.node as usize].world * c.local;
        }
    }

    /// Points in every cloud (before culling).
    pub fn count(&self) -> u32 {
        self.clouds.iter().map(|c| c.count).sum()
    }

    /// The draws this module took.
    pub fn sources(&self) -> impl Iterator<Item = usize> + '_ {
        self.clouds.iter().map(|c| c.source)
    }

    /// Upload this frame's values and record the culling pass. `pixel_scale`: the line/point scale setting.
    pub fn record(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &OrbitCamera,
        size: (u32, u32),
        (pixel_scale, lod): (f32, bool),
    ) {
        if self.clouds.is_empty() {
            return;
        }
        let aspect = size.0 as f32 / size.1.max(1) as f32;
        let view_proj = camera.projection(aspect) * camera.view();
        let focal = size.1 as f32 * 0.5 / (camera.fov_y(aspect) * 0.5).tan();
        let (w, h) = (size.0.max(1) as f32, size.1.max(1) as f32);
        for c in &self.clouds {
            let scale = c.model.x_axis.truncate().length();
            let u = U {
                view_proj: view_proj.to_cols_array_2d(),
                model: c.model.to_cols_array_2d(),
                eye: camera.eye().extend(c.spacing * scale).into(),
                lod: [focal, MIN_KEEP, c.count as f32, if lod { 1.0 } else { 0.0 }],
                style: [c.style.scale, c.style.min, c.style.max, pixel_scale],
                att: c.style.attenuation.extend(0.0).into(),
                viewport: [w, h, 1.0 / w, 1.0 / h],
                color: c.color,
            };
            queue.write_buffer(&c.uniform, 0, bytemuck::bytes_of(&u));
            queue.write_buffer(&c.args, 0, bytemuck::cast_slice(&[6u32, 0, 0, 0]));
        }
        let mut pass = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("point cull"), timestamp_writes: None });
        pass.set_pipeline(&self.cull);
        for c in &self.clouds {
            pass.set_bind_group(0, &c.cull, &[]);
            let groups = c.count.div_ceil(256);
            // Past 65535 groups the rest go in rows (the shader adds `id.y × groups.x × 256`).
            let (x, y) = if groups > 65_535 { (65_535, groups.div_ceil(65_535)) } else { (groups.max(1), 1) };
            pass.dispatch_workgroups(x, y, 1);
        }
    }

    pub fn prepare(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat, samples: u32) {
        if self.clouds.is_empty() || self.pipeline.as_ref().is_some_and(|(k, _)| *k == (format, samples)) {
            return;
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("points"),
            bind_group_layouts: &[Some(&self.draw_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("points"),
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
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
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
        self.pipeline = Some(((format, samples), pipeline));
    }

    /// Draw into the scene pass; returns the draw calls.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) -> u32 {
        let Some((_, pipeline)) = &self.pipeline else { return 0 };
        pass.set_pipeline(pipeline);
        for c in &self.clouds {
            pass.set_bind_group(0, &c.draw, &[]);
            pass.draw_indirect(&c.args, 0);
        }
        self.clouds.len() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spacing_of_a_flat_grid() {
        let pts: Vec<glam::Vec3> =
            (0..100).flat_map(|i| (0..100).map(move |j| glam::Vec3::new(i as f32, 0.0, j as f32))).collect();
        let mesh = x3d_scene::geometry::point_set(&pts, None);
        let s = spacing(&mesh);
        assert!((s - 0.99).abs() < 0.02, "{s}");
    }

    #[test]
    fn colours_pack_as_rgba8() {
        let bits = pack([1.0, 0.5, 0.0, 1.0]).to_bits();
        assert_eq!(bits, 0xff00_80ff);
    }
}
