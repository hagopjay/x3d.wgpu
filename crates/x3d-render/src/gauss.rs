//! X3D `GaussianSplats` drawn as 3D Gaussian splats (S6): the pipeline of current 3DGS renderers, all on the GPU.
//! 1. `shaders/gpre.wgsl`, once per splat: frustum cull, projected 2D covariance, colour with SH degrees 1-3
//!    for this eye, and a sortable depth key;
//! 2. the order, back to front: by default `shaders/gcount.wgsl`, a counting sort over 65,536 depth buckets
//!    that leaves culled splats out and sizes an indirect draw (what production web viewers do; not stable
//!    within a bucket); with `exact_sort`, `shaders/gradix.wgsl`, a stable LSD radix sort of the full 32-bit
//!    depth (8 passes of 4 bits), which matches the CPU sort exactly;
//! 3. `shaders/gauss.wgsl`: one quad per splat, blended premultiplied "over".
//!
//! The CPU sort is kept as the reference the GPU sort is witnessed against (`gpu_sort = false`).
//!
//! Clouds marked `additive` (gravity clouds, or `MetadataString draw "additive"`) are left to
//! [`crate::splats::Splats`], which draws them as glowing points.
//!
//! Colour: 3DGS renderers blend display-referred colours (0.5 + C0 × SH) as they are. On a plain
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
    cam: [f32; 4],
    range: [f32; 4],
}

const PASSES: u32 = 8; // 32-bit keys, 4 bits a pass
const BLOCK: usize = 4096; // keys a radix workgroup

#[derive(Debug)]
struct Cloud {
    node: u32,
    model: glam::Mat4,
    n: u32,
    centre: glam::Vec3,
    centres: Vec<glam::Vec3>,
    keys: Vec<(f32, u32)>,
    uniform: wgpu::Buffer,
    /// valsA: the draw order after an even number of radix passes.
    order: wgpu::Buffer,
    group: wgpu::BindGroup,
    pre_group: wgpu::BindGroup,
    /// Radix bind groups: A -> B and B -> A.
    radix: [wgpu::BindGroup; 2],
    count_group: wgpu::BindGroup,
    hist16: wgpu::Buffer,
    indirect: wgpu::Buffer,
    radius: f32,
    blocks: u32,
    sh_degree: u32,
    sh_words: u32,
    def: String,
    label: u32,
    deform_uniform: wgpu::Buffer,
    /// The preprocess compiled with a deform Script's WGSL, and that WGSL.
    deform: Option<(String, wgpu::ComputePipeline)>,
}

#[derive(Debug)]
struct Compute {
    pre_layout: wgpu::BindGroupLayout,
    pre: wgpu::ComputePipeline,
    pre_source: String,
    radix_layout: wgpu::BindGroupLayout,
    count: wgpu::ComputePipeline,
    scan: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    count_layout: wgpu::BindGroupLayout,
    cscan: wgpu::ComputePipeline,
    cscatter: wgpu::ComputePipeline,
    stride: u64,
}

/// f32 -> IEEE half, round to nearest even (enough for SH coefficients in -1..1).
fn f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let h = ((exp as u32) << 10) | (man >> 13);
    let round = (man & 0x1fff) > 0x1000 || ((man & 0x1fff) == 0x1000 && (h & 1) == 1);
    sign | (h + u32::from(round)) as u16
}

/// The 3DGS draw of a scene's (non-additive) GaussianSplats.
#[derive(Debug)]
pub struct Gauss {
    layout: wgpu::BindGroupLayout,
    shader: wgpu::ShaderModule,
    pipeline: Option<(wgpu::TextureFormat, u32, wgpu::RenderPipeline)>,
    compute: Compute,
    clouds: Vec<Cloud>,
    /// Clouds back to front (by the view depth of their centre), drawn in this order.
    draw_order: Vec<usize>,
    /// Sort the splats and the clouds each frame (on by default). Off is the "no sort" control of the S6 witness.
    pub sort: bool,
    /// Sort on the GPU (on by default); off sorts on the CPU, the reference the GPU sort is checked against.
    pub gpu_sort: bool,
    /// View-dependent colour (SH above degree 0) on; off draws the base colour only.
    pub sh: bool,
    /// Sort with the exact 32-bit radix sort instead of the 16-bit counting sort.
    pub exact_sort: bool,
    /// Draw labels instead of colours (`DebugView::ObjectId`, S7 perception).
    pub id_view: bool,
}

fn e(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
}

fn layout_entry(
    binding: u32,
    vis: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
    dynamic: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: None },
        count: None,
    }
}

impl Gauss {
    /// `None` where the vertex stage cannot read storage buffers (WebGL2) or compute is too small.
    pub fn new(device: &wgpu::Device) -> Option<Self> {
        let l = device.limits();
        if l.max_storage_buffers_per_shader_stage < 6
            || l.max_compute_workgroup_size_x < 256
            || l.max_compute_workgroup_storage_size < 16384
        {
            return None;
        }
        use wgpu::BufferBindingType as B;
        use wgpu::ShaderStages as S;
        let ro = B::Storage { read_only: true };
        let rw = B::Storage { read_only: false };
        let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/gauss.wgsl"));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gaussian splats"),
            // The uniform is read by the fragment stage too (the ObjectId view's label, S7).
            entries: &[
                layout_entry(0, S::VERTEX | S::FRAGMENT, B::Uniform, false),
                layout_entry(1, S::VERTEX, ro, false),
                layout_entry(2, S::VERTEX, ro, false),
            ],
        });
        let c = S::COMPUTE;
        let pre_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat preprocess"),
            entries: &[
                layout_entry(0, c, B::Uniform, false),
                layout_entry(1, c, ro, false),
                layout_entry(2, c, ro, false),
                layout_entry(3, c, rw, false),
                layout_entry(4, c, rw, false),
                layout_entry(5, c, rw, false),
                layout_entry(6, c, rw, false),
                layout_entry(7, c, B::Uniform, false),
            ],
        });
        let count_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat counting sort"),
            entries: &[
                layout_entry(0, c, ro, false),
                layout_entry(1, c, rw, false),
                layout_entry(2, c, rw, false),
                layout_entry(3, c, rw, false),
                layout_entry(4, c, B::Uniform, false),
            ],
        });
        let radix_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat radix sort"),
            entries: &[
                layout_entry(0, c, B::Uniform, true),
                layout_entry(1, c, ro, false),
                layout_entry(2, c, ro, false),
                layout_entry(3, c, rw, false),
                layout_entry(4, c, rw, false),
                layout_entry(5, c, rw, false),
            ],
        });
        let pipe = |module: &wgpu::ShaderModule, layout: &wgpu::BindGroupLayout, entry: &str| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pre_source = include_str!("shaders/gpre.wgsl").to_owned();
        let pre_mod = device.create_shader_module(wgpu::include_wgsl!("shaders/gpre.wgsl"));
        let radix_mod = device.create_shader_module(wgpu::include_wgsl!("shaders/gradix.wgsl"));
        let count_mod = device.create_shader_module(wgpu::include_wgsl!("shaders/gcount.wgsl"));
        let compute = Compute {
            pre: pipe(&pre_mod, &pre_layout, "pre"),
            pre_source,
            count: pipe(&radix_mod, &radix_layout, "count"),
            scan: pipe(&radix_mod, &radix_layout, "scan"),
            scatter: pipe(&radix_mod, &radix_layout, "scatter"),
            cscan: pipe(&count_mod, &count_layout, "scan"),
            cscatter: pipe(&count_mod, &count_layout, "scatter"),
            count_layout,
            pre_layout,
            radix_layout,
            stride: u64::from(l.min_uniform_buffer_offset_alignment).max(16),
        };
        Some(Self {
            layout,
            shader,
            pipeline: None,
            compute,
            clouds: Vec::new(),
            draw_order: Vec::new(),
            sort: true,
            gpu_sort: true,
            sh: true,
            exact_sort: false,
            id_view: false,
        })
    }

    /// Which sort runs: "gpu", "cpu" or "off".
    pub fn sort_kind(&self) -> &'static str {
        match (self.sort, self.gpu_sort, self.exact_sort) {
            (false, _, _) => "off",
            (true, true, false) => "gpu counting (16-bit)",
            (true, true, true) => "gpu radix (exact)",
            (true, false, _) => "cpu",
        }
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
        let st = wgpu::BufferUsages::STORAGE;
        let splats = buffer("gaussian splats", data.len() * 16, st);
        queue.write_buffer(&splats, 0, bytemuck::cast_slice(&data));
        // SH above degree 0, as f16 pairs: ceil(3K / 2) words a splat.
        let k = x3d_scene::spz_sh_count(s.sh_degree);
        let (sh_degree, sh_words) = if k > 0 && s.sh.len() == n * k * 3 {
            (u32::from(s.sh_degree), (3 * k as u32).div_ceil(2))
        } else {
            (0, 0)
        };
        let mut words: Vec<u32> = Vec::with_capacity(n * sh_words as usize);
        if sh_words > 0 {
            for i in 0..n {
                let c = &s.sh[i * 3 * k..(i + 1) * 3 * k];
                for w in 0..sh_words as usize {
                    let lo = u32::from(f16(c[2 * w]));
                    let hi = c.get(2 * w + 1).map_or(0, |&x| u32::from(f16(x)));
                    words.push(lo | (hi << 16));
                }
            }
        }
        let sh = buffer("gaussian splat SH", words.len() * 4, st);
        if !words.is_empty() {
            queue.write_buffer(&sh, 0, bytemuck::cast_slice(&words));
        }
        let proj = buffer("gaussian splat projected", n * 48, st);
        let keys_a = buffer("splat keys A", n * 4, st);
        let order = buffer("splat order (values A)", n * 4, st);
        let keys_b = buffer("splat keys B", n * 4, st);
        let vals_b = buffer("splat values B", n * 4, st);
        let initial: Vec<u32> = (0..n as u32).collect();
        queue.write_buffer(&order, 0, bytemuck::cast_slice(&initial));
        let blocks = n.div_ceil(BLOCK) as u32;
        let hist = buffer("splat radix histogram", 16 * blocks as usize * 4, st);
        let stride = self.compute.stride as usize;
        let mut params = vec![0u8; PASSES as usize * stride];
        for pass in 0..PASSES as usize {
            let v: [u32; 4] = [4 * pass as u32, n as u32, blocks, 0];
            params[pass * stride..pass * stride + 16].copy_from_slice(bytemuck::cast_slice(&v));
        }
        let params_buf = buffer("splat radix passes", params.len(), wgpu::BufferUsages::UNIFORM);
        queue.write_buffer(&params_buf, 0, &params);
        let uniform = buffer("gaussian splat uniform", size_of::<G>(), wgpu::BufferUsages::UNIFORM);
        let bind = |layout, entries: &[wgpu::BindGroupEntry]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("gaussian splats"), layout, entries })
        };
        let group = bind(&self.layout, &[e(0, &uniform), e(1, &proj), e(2, &order)]);
        let hist16 = buffer("splat depth buckets", 65536 * 4, st);
        let indirect = buffer("splat draw args", 16, st | wgpu::BufferUsages::INDIRECT);
        queue.write_buffer(&indirect, 0, bytemuck::cast_slice(&[6u32, n as u32, 0, 0]));
        let nbuf = buffer("splat count", 16, wgpu::BufferUsages::UNIFORM);
        queue.write_buffer(&nbuf, 0, bytemuck::cast_slice(&[n as u32, 0, 0, 0]));
        let deform_uniform = buffer("splat deform fields", 256, wgpu::BufferUsages::UNIFORM);
        let pre_group = bind(
            &self.compute.pre_layout,
            &[
                e(0, &uniform),
                e(1, &splats),
                e(2, &sh),
                e(3, &proj),
                e(4, &keys_a),
                e(5, &order),
                e(6, &hist16),
                e(7, &deform_uniform),
            ],
        );
        let count_group = bind(
            &self.compute.count_layout,
            &[e(0, &keys_a), e(1, &order), e(2, &hist16), e(3, &indirect), e(4, &nbuf)],
        );
        let p0 = wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &params_buf,
                offset: 0,
                size: wgpu::BufferSize::new(16),
            }),
        };
        let ab = bind(
            &self.compute.radix_layout,
            &[p0.clone(), e(1, &keys_a), e(2, &order), e(3, &keys_b), e(4, &vals_b), e(5, &hist)],
        );
        let ba = bind(
            &self.compute.radix_layout,
            &[p0, e(1, &keys_b), e(2, &vals_b), e(3, &keys_a), e(4, &order), e(5, &hist)],
        );
        let centre = s.position.iter().fold(glam::Vec3::ZERO, |a, p| a + *p) / n.max(1) as f32;
        let radius = s.position.iter().map(|p| p.distance(centre)).fold(0.0f32, f32::max);
        Cloud {
            node: s.node,
            model: scene.nodes[s.node as usize].world,
            n: n as u32,
            centre,
            centres: s.position.clone(),
            keys: Vec::new(),
            uniform,
            order,
            group,
            pre_group,
            radix: [ab, ba],
            count_group,
            hist16,
            indirect,
            radius,
            blocks,
            sh_degree,
            sh_words,
            def: s.def.clone(),
            label: s.label,
            deform_uniform,
            deform: None,
        }
    }

    /// Apply a deform Script (deform.rs) to the clouds DEFed `target`: compile its WGSL into this cloud's
    /// preprocess (once per new source) and upload its fields. Returns how many clouds it reached.
    pub fn set_deform(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &str,
        source: &str,
        slots: &[[f32; 4]; 16],
    ) -> u32 {
        let mut hits = 0;
        for c in self.clouds.iter_mut().filter(|c| c.def == target) {
            hits += 1;
            queue.write_buffer(&c.deform_uniform, 0, bytemuck::cast_slice(slots));
            if c.deform.as_ref().is_some_and(|(s, _)| s == source) {
                continue;
            }
            let base = &self.compute.pre_source;
            let (a, b) = (base.find("// DEFORM BEGIN").unwrap(), base.find("// DEFORM END").unwrap());
            let wgsl = format!("{}{}\n{}", &base[..a], source, &base[b..]);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("splat preprocess + deform"),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("splat deform"),
                bind_group_layouts: &[Some(&self.compute.pre_layout)],
                immediate_size: 0,
            });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("splat preprocess + deform"),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("pre"),
                compilation_options: Default::default(),
                cache: None,
            });
            c.deform = Some((source.to_owned(), pipe));
        }
        hits
    }

    /// Splats drawn this way.
    pub fn count(&self) -> u32 {
        self.clouds.iter().map(|c| c.n).sum()
    }

    /// Put each cloud where its transform node is now.
    pub fn follow(&mut self, scene: &Scene) {
        for c in &mut self.clouds {
            if let Some(n) = scene.nodes.get(c.node as usize) {
                c.model = n.world;
            }
        }
    }

    /// Preprocess, sort, upload the camera; called once a frame before the scene pass.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &OrbitCamera,
        size: (u32, u32),
        target: (wgpu::TextureFormat, u32),
        hdr: bool,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        if self.clouds.is_empty() {
            return;
        }
        let aspect = size.0 as f32 / size.1.max(1) as f32;
        let proj = camera.projection(aspect);
        let linear = hdr || target.0.is_srgb();
        let mut depths = Vec::with_capacity(self.clouds.len());
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("splats") });
        let mut cpu_orders = Vec::new();
        let mut full_draws = Vec::new();
        let fast = self.sort && self.gpu_sort && !self.exact_sort;
        for (ci, c) in self.clouds.iter_mut().enumerate() {
            let mv = camera.view() * c.model;
            // Depth range for the 16-bit buckets: the cloud's bounding sphere seen from here.
            let scale = c.model.x_axis.truncate().length().max(1e-6);
            let tz = -mv.transform_point3(c.centre).z;
            // A deformed cloud may leave its bounds: give its buckets twice the room.
            let r = c.radius * scale * if c.deform.is_some() { 2.0 } else { 1.0 };
            let (near, far) = ((tz - r).max(0.02), (tz + r).max(0.03));
            let u = G {
                mv: mv.to_cols_array_2d(),
                proj: proj.to_cols_array_2d(),
                vp: [
                    size.0 as f32,
                    size.1 as f32,
                    proj.x_axis.x * size.0 as f32 / 2.0,
                    proj.y_axis.y * size.1 as f32 / 2.0,
                ],
                flags: [
                    if linear { 1.0 } else { 0.0 },
                    if self.sh { c.sh_degree as f32 } else { 0.0 },
                    c.sh_words as f32,
                    c.n as f32,
                ],
                cam: c.model.inverse().transform_point3(camera.eye()).extend(1.0).to_array(),
                range: [
                    near,
                    65535.0 / (far - near).max(1e-6),
                    if fast { 1.0 } else { 0.0 },
                    if self.id_view { (c.label + 1) as f32 } else { 0.0 },
                ],
            };
            queue.write_buffer(&c.uniform, 0, bytemuck::bytes_of(&u));
            if fast {
                enc.clear_buffer(&c.hist16, 0, None);
            } else {
                full_draws.push(ci);
            }
            if self.sort && !self.gpu_sort {
                // The reference: back to front, the most negative view-space z first, on the CPU.
                let row = mv.row(2);
                c.keys.clear();
                c.keys.extend(c.centres.iter().enumerate().map(|(i, p)| (row.truncate().dot(*p) + row.w, i as u32)));
                c.keys.sort_by(|a, b| a.0.total_cmp(&b.0));
                cpu_orders.push((ci, c.keys.iter().map(|k| k.1).collect::<Vec<u32>>()));
            }
            depths.push(mv.transform_point3(c.centre).z);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("splats"),
                timestamp_writes: timestamps,
            });
            for c in &self.clouds {
                pass.set_pipeline(c.deform.as_ref().map_or(&self.compute.pre, |(_, p)| p));
                pass.set_bind_group(0, &c.pre_group, &[]);
                pass.dispatch_workgroups(c.n.div_ceil(256), 1, 1);
                if fast {
                    pass.set_bind_group(0, &c.count_group, &[]);
                    pass.set_pipeline(&self.compute.cscan);
                    pass.dispatch_workgroups(1, 1, 1);
                    pass.set_pipeline(&self.compute.cscatter);
                    pass.dispatch_workgroups(c.n.div_ceil(256), 1, 1);
                } else if self.sort && self.gpu_sort {
                    for p in 0..PASSES {
                        let g = &c.radix[(p % 2) as usize];
                        let off = [p * self.compute.stride as u32];
                        pass.set_bind_group(0, g, &off);
                        pass.set_pipeline(&self.compute.count);
                        pass.dispatch_workgroups(c.blocks, 1, 1);
                        pass.set_pipeline(&self.compute.scan);
                        pass.dispatch_workgroups(1, 1, 1);
                        pass.set_pipeline(&self.compute.scatter);
                        pass.dispatch_workgroups(c.blocks, 1, 1);
                    }
                }
            }
        }
        queue.submit([enc.finish()]);
        // Written after the preprocess (which resets the order to identity) and before the draw's submit.
        for (ci, order) in cpu_orders {
            queue.write_buffer(&self.clouds[ci].order, 0, bytemuck::cast_slice(&order));
        }
        for ci in full_draws {
            let c = &self.clouds[ci];
            queue.write_buffer(&c.indirect, 0, bytemuck::cast_slice(&[6u32, c.n, 0, 0]));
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
            pass.draw_indirect(&c.indirect, 0);
        }
        self.clouds.len() as u32
    }
}
