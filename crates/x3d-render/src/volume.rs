//! X3D volume rendering ([`x3d_scene::volume`]): each volume's box is drawn after the scene's
//! other draws, and its fragments ray-march the voxels (`shaders/volume.wgsl`). No compute is
//! needed, so it runs on WebGL2-class GPUs too.
//!
//! The box's front faces are depth-tested against the scene, so a shape in front hides the volume;
//! a shape *inside* the box does not cut the rays short (the depth buffer is not read). With the
//! camera inside the box its back faces are drawn instead, over everything.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use x3d_scene::Scene;
use x3d_scene::volume::{Kind, MAX_OPS, MAX_RUNS, Projection, StyleOp, Volume};

use crate::camera::OrbitCamera;
use crate::renderer::DEPTH_FORMAT;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuOp {
    k: [u32; 4],
    p: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
    c3: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct U {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    eye: [f32; 4],
    dims: [f32; 4],
    light: [f32; 4],
    voxel: [f32; 4],
    mode: [u32; 4],
    extra: [f32; 4],
    iso: [[f32; 4]; 2],
    runs: [[u32; 4]; MAX_RUNS],
    ops: [GpuOp; MAX_OPS],
}

const _: () = assert!(size_of::<U>() == 1664);

/// Samples per ray at most (the shader stops at 1024 too).
const MAX_STEPS: f32 = 512.0;

#[derive(Debug)]
struct Item {
    spec: Volume,
    model: Mat4,
    uniform: wgpu::Buffer,
    group: wgpu::BindGroup,
    /// 1 / texels per axis.
    voxel: Vec3,
    components: u8,
    nearest: bool,
    /// The camera is inside the box this frame: draw the back faces.
    inside: bool,
}

#[derive(Debug)]
pub struct Volumes {
    layout: wgpu::BindGroupLayout,
    shader: wgpu::ShaderModule,
    smooth: wgpu::Sampler,
    nearest: wgpu::Sampler,
    /// (format, samples) → (outside pipeline, inside pipeline).
    pipelines: Option<((wgpu::TextureFormat, u32), [wgpu::RenderPipeline; 2])>,
    items: Vec<Item>,
    /// Towards the scene's first directional light that is on, and its intensity (without a headlight).
    sun: (Vec3, f32),
}

/// Towards the first directional light of layer 0 that is on, with its intensity.
fn sun(scene: &Scene) -> (Vec3, f32) {
    scene
        .lights
        .iter()
        .find_map(|l| match l.kind {
            x3d_scene::LightKind::Directional { direction } if l.on && l.layer == 0 => {
                Some((-direction.normalize_or(Vec3::NEG_Y), l.intensity))
            }
            _ => None,
        })
        .unwrap_or((Vec3::new(0.3, 0.8, 0.5).normalize(), 1.0))
}

fn tex3d(device: &wgpu::Device, queue: &wgpu::Queue, t: &x3d_scene::Texture3D) -> wgpu::Texture {
    let [w, h, d] = t.size;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(&t.label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: d },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        &t.data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * w), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: d },
    );
    texture
}

fn tex2d(device: &wgpu::Device, queue: &wgpu::Queue, img: &image::RgbaImage) -> wgpu::Texture {
    let (w, h) = img.dimensions();
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("volume transfer function"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        img.as_raw(),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * w), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    texture
}

/// The transfer function's picture, flipped so that t = 0 (no gradient) is its bottom row.
fn transfer_image(t: &x3d_scene::TextureRef) -> Option<image::RgbaImage> {
    let img = match &t.inline {
        Some(bytes) => image::load_from_memory(bytes),
        None => image::open(&t.path),
    };
    match img {
        Ok(i) => Some(image::imageops::flip_vertical(&i.to_rgba8())),
        Err(e) => {
            log::warn!("volume transfer function {}: {e}", t.path.display());
            None
        }
    }
}

fn op(o: &StyleOp) -> GpuOp {
    let z = [0.0; 4];
    let c = |v: glam::Vec4| -> [f32; 4] { v.into() };
    let c3 = |v: Vec3| -> [f32; 4] { v.extend(1.0).into() };
    match *o {
        StyleOp::OpacityMap { transfer } => GpuOp { k: [1, 0, 0, u32::from(transfer)], p: z, c1: z, c2: z, c3: z },
        StyleOp::Boundary { retained, boundary, factor } => {
            GpuOp { k: [2, 0, 0, 0], p: [retained, boundary, factor, 0.0], c1: z, c2: z, c3: z }
        }
        StyleOp::Edge { color, threshold } => {
            GpuOp { k: [3, 0, 0, 0], p: [threshold, 0.0, 0.0, 0.0], c1: c(color), c2: z, c3: z }
        }
        StyleOp::Silhouette { retained, boundary, sharpness } => {
            GpuOp { k: [4, 0, 0, 0], p: [retained, boundary, sharpness, 0.0], c1: z, c2: z, c3: z }
        }
        StyleOp::Tone { cool, warm } => GpuOp { k: [5, 0, 0, 0], p: z, c1: c(cool), c2: c(warm), c3: z },
        StyleOp::Cartoon { orthogonal, parallel, steps } => {
            GpuOp { k: [6, 0, 0, steps], p: z, c1: c(orthogonal), c2: c(parallel), c3: z }
        }
        StyleOp::Shaded { lighting, diffuse, specular, emissive, shininess, alpha, material } => GpuOp {
            k: [7, 0, 0, 0],
            p: [shininess, alpha, f32::from(u8::from(lighting)), f32::from(u8::from(material))],
            c1: c3(diffuse),
            c2: c3(specular),
            c3: c3(emissive),
        },
        StyleOp::Blended { weights, functions, .. } => GpuOp {
            k: [8, functions[0].code(), functions[1].code(), 0],
            p: [weights[0], weights[1], 0.0, 0.0],
            c1: z,
            c2: z,
            c3: z,
        },
    }
}

impl Volumes {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/volume.wgsl"));
        let tex = |binding, dim| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: dim,
                multisampled: false,
            },
            count: None,
        };
        let sampler = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        use wgpu::TextureViewDimension as D;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("volume"),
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
                tex(1, D::D3),
                tex(2, D::D3),
                tex(3, D::D3),
                tex(4, D::D2),
                sampler(5),
                sampler(6),
            ],
        });
        let make = |filter| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("volume"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: filter,
                min_filter: filter,
                ..Default::default()
            })
        };
        Self {
            layout,
            shader,
            smooth: make(wgpu::FilterMode::Linear),
            nearest: make(wgpu::FilterMode::Nearest),
            pipelines: None,
            items: Vec::new(),
            sun: (Vec3::Y, 1.0),
        }
    }

    pub fn set_scene(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &Scene) {
        self.items.clear();
        self.sun = sun(scene);
        if scene.volumes.is_empty() {
            return;
        }
        let max = device.limits().max_texture_dimension_3d;
        let mut uploads: HashMap<u32, Option<wgpu::TextureView>> = HashMap::new();
        let mut view_of = |i: u32| -> Option<wgpu::TextureView> {
            uploads
                .entry(i)
                .or_insert_with(|| {
                    let t = scene.textures_3d.get(i as usize)?;
                    if t.size.iter().any(|&n| n > max || n == 0) {
                        log::warn!("{}: {:?} texels is past this GPU's 3D texture limit {max}", t.label, t.size);
                        return None;
                    }
                    Some(tex3d(device, queue, t).create_view(&Default::default()))
                })
                .clone()
        };
        let blank = x3d_scene::Texture3D {
            size: [1, 1, 1],
            components: 1,
            data: vec![0; 4],
            repeat: [false; 3],
            nearest: true,
            label: "no texture".into(),
        };
        let blank3 = tex3d(device, queue, &blank).create_view(&Default::default());
        let white = tex2d(device, queue, &image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4])))
            .create_view(&Default::default());
        for v in &scene.volumes {
            let Some(voxels) = view_of(v.voxels) else { continue };
            let t = &scene.textures_3d[v.voxels as usize];
            let ids = match &v.kind {
                Kind::Segmented { ids: Some(i), .. } => view_of(*i),
                _ => None,
            };
            let blend = v.ops.iter().find_map(|o| match o {
                StyleOp::Blended { voxels, .. } => view_of(*voxels),
                _ => None,
            });
            let transfer = v
                .transfer
                .as_ref()
                .and_then(transfer_image)
                .map(|img| tex2d(device, queue, &img).create_view(&Default::default()));
            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("volume uniform"),
                size: size_of::<U>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&v.label),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&voxels) },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(ids.as_ref().unwrap_or(&blank3)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(blend.as_ref().unwrap_or(&blank3)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(transfer.as_ref().unwrap_or(&white)),
                    },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.smooth) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.nearest) },
                ],
            });
            let mut spec = v.clone();
            if transfer.is_none() {
                for o in &mut spec.ops {
                    if let StyleOp::OpacityMap { transfer } = o {
                        *transfer = false;
                    }
                }
            }
            if ids.is_none()
                && let Kind::Segmented { ids, .. } = &mut spec.kind
            {
                *ids = None;
            }
            self.items.push(Item {
                model: scene.nodes[v.node as usize].world,
                voxel: Vec3::new(1.0 / t.size[0] as f32, 1.0 / t.size[1] as f32, 1.0 / t.size[2] as f32),
                components: t.components,
                nearest: t.nearest,
                spec,
                uniform,
                group,
                inside: false,
            });
        }
    }

    /// Volumes follow their Transforms.
    pub fn advance(&mut self, scene: &Scene) {
        self.sun = sun(scene);
        for it in &mut self.items {
            it.model = scene.nodes[it.spec.node as usize].world;
        }
    }

    pub fn count(&self) -> usize {
        self.items.len()
    }

    /// Upload this frame's values (lit by the headlight when it is on), farthest volume first.
    pub fn write(&mut self, queue: &wgpu::Queue, camera: &OrbitCamera, aspect: f32, headlight: bool) {
        if self.items.is_empty() {
            return;
        }
        let view_proj = camera.projection(aspect) * camera.view();
        let eye = camera.eye();
        let (to_light, intensity) = if headlight { (-camera.forward(), 1.0) } else { self.sun };
        let far = |it: &Item| it.model.w_axis.truncate().distance_squared(eye);
        self.items.sort_by(|a, b| far(b).total_cmp(&far(a)));
        let (near, _) = camera.near_far();
        for it in &mut self.items {
            let v = &it.spec;
            let inv = it.model.inverse();
            let local_eye = inv.transform_point3(eye);
            let light = inv.transform_vector3(to_light).normalize_or(Vec3::Y);
            let d = v.dimensions.max(Vec3::splat(1e-6));
            // Inside, or so near that the near plane may cut the front faces away.
            let scale = it.model.x_axis.truncate().length().max(1e-6);
            let outside_by = (local_eye.abs() - d * 0.5).max(Vec3::ZERO).length() * scale;
            it.inside = outside_by <= near * 2.0;
            // One voxel's length along the box, and a step no shorter than the box over MAX_STEPS.
            let voxel_len = (d * it.voxel).min_element();
            let step = (voxel_len * 0.7).max(d.length() / MAX_STEPS);
            let (kind, extra0, extra1) = match &v.kind {
                Kind::Plain => (0, 0.0, 0.0),
                Kind::Segmented { .. } => (1, 0.0, 0.0),
                Kind::Iso { tolerance, .. } => (2, *tolerance, 0.0),
                Kind::Projection { mode, threshold } => (
                    3,
                    *threshold,
                    match mode {
                        Projection::Max => 0.0,
                        Projection::Min => 1.0,
                        Projection::Average => 2.0,
                    },
                ),
            };
            let mut iso = [[0.0; 4]; 2];
            let mut nv = 0;
            if let Kind::Iso { values, .. } = &v.kind {
                for (i, x) in values.iter().take(8).enumerate() {
                    iso[i / 4][i % 4] = *x;
                }
                nv = values.len().min(8);
            }
            let mut runs = [[0u32; 4]; MAX_RUNS];
            let enabled = match &v.kind {
                Kind::Segmented { enabled, .. } => enabled.as_slice(),
                _ => &[],
            };
            for (i, (r, slot)) in v.runs.iter().zip(&mut runs).enumerate() {
                *slot = [r.0, r.1, u32::from(enabled.get(i).copied().unwrap_or(true)), 0];
            }
            let mut ops = [GpuOp::zeroed(); MAX_OPS];
            for (o, slot) in v.ops.iter().zip(&mut ops) {
                *slot = op(o);
            }
            let flags = u32::from(v.transfer.is_some())
                | u32::from(matches!(v.kind, Kind::Segmented { ids: Some(_), .. })) << 1
                | u32::from(it.nearest) << 3;
            let u = U {
                view_proj: view_proj.to_cols_array_2d(),
                model: it.model.to_cols_array_2d(),
                eye: local_eye.extend(step).into(),
                dims: d.extend(voxel_len).into(),
                light: light.extend(intensity).into(),
                voxel: it.voxel.extend(0.0).into(),
                mode: [kind, u32::from(it.components), v.runs.len().min(MAX_RUNS) as u32, flags],
                extra: [extra0, extra1, nv as f32, 0.0],
                iso,
                runs,
                ops,
            };
            queue.write_buffer(&it.uniform, 0, bytemuck::bytes_of(&u));
        }
    }

    pub fn prepare(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat, samples: u32) {
        if self.items.is_empty() || self.pipelines.as_ref().is_some_and(|(k, _)| *k == (format, samples)) {
            return;
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("volume"),
            bind_group_layouts: &[Some(&self.layout)],
            immediate_size: 0,
        });
        let over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let make = |inside: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if inside { "volume (inside)" } else { "volume" }),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(if inside { wgpu::Face::Front } else { wgpu::Face::Back }),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(if inside {
                        wgpu::CompareFunction::Always
                    } else {
                        wgpu::CompareFunction::LessEqual
                    }),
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
            })
        };
        self.pipelines = Some(((format, samples), [make(false), make(true)]));
    }

    /// Draw into the scene pass (layer 0's volumes); returns the draw calls.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) -> u32 {
        let Some((_, [outside, inside])) = &self.pipelines else { return 0 };
        let mut n = 0;
        for it in self.items.iter().filter(|it| it.spec.layer == 0) {
            pass.set_pipeline(if it.inside { inside } else { outside });
            pass.set_bind_group(0, &it.group, &[]);
            pass.draw(0..36, 0..1);
            n += 1;
        }
        n
    }
}
