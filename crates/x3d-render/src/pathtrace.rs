//! Truth mode: a progressive GPU path tracer for the same scenes the rasterizer draws.
//!
//! 🎨 The rasterizer is fast because it guesses: shadow maps, screen-space AO, one bounce of
//! ambient. A path tracer guesses nothing. From every pixel it follows light backwards, bounce by
//! bounce, and averages many such paths; given enough of them the picture converges to what the
//! scene's lights and materials really produce: soft contact shadows, light bleeding from one
//! surface onto the next, the sky lighting what it can see. That makes it the reference the
//! rasterizer's approximations are judged against (`x3d-view render --truth 256`).
//!
//! - **Geometry**: every triangle draw, in world space, under one BVH (binned SAH, built on the CPU).
//! - **Materials**: PhysicalMaterial as the rasterizer's glTF BRDF (Lambert + GGX, height-correlated
//!   Smith, Schlick); classic Material as a dielectric with roughness from `shininess`; emissive
//!   colours emit. Textures are not sampled yet (their base colour factor is).
//! - **Lights**: X3D directional, point and spot lights (attenuation, radius, beam/cut-off) by next-
//!   event estimation with shadow rays (X3D scoping is not applied: a scoped light lights everything),
//!   plus the headlight when it is on; emissive surfaces
//!   by being hit. The sky is the Background's colour for camera rays; light comes from it only
//!   through an EnvironmentLight, as in the rasterizer.
//! - Up to 8 bounces, Russian roulette from the third; one sample per pixel per frame, accumulated.

use glam::{Mat3, Mat4, Vec3};
use x3d_scene::{LightKind, Scene, Topology};

use crate::camera::OrbitCamera;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuTri {
    /// xyz positions; v0.w = material index (as bits).
    v: [[f32; 4]; 3],
    n: [[f32; 4]; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuNode {
    min: [f32; 3],
    /// Leaf: first triangle. Inner: the right child (the left one follows this node).
    index: u32,
    max: [f32; 3],
    /// Triangles in a leaf; 0 for an inner node.
    count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuMaterial {
    /// rgb base colour, a = metallic.
    base: [f32; 4],
    /// rgb emissive, a = roughness.
    emissive: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuLight {
    color: [f32; 4],     // rgb × intensity, w = kind (0 dir, 1 point, 2 spot)
    position: [f32; 4],  // xyz, w = radius
    direction: [f32; 4], // xyz (towards where it shines), w = beamWidth
    atten: [f32; 4],     // xyz attenuation, w = cutOffAngle
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    inv_view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    /// The camera's forward direction (the headlight's), w = 1 if the headlight is on.
    forward: [f32; 4],
    /// width, height, frame index, light count
    dims: [u32; 4],
    /// rgb sky seen by camera rays, w = exposure
    sky: [f32; 4],
    /// x = max bounces, y = 1 if the output is sRGB-encoded by the shader, z = env on, w = triangle count
    opts: [u32; 4],
    /// EnvironmentLight irradiance SH (rgb), cosine-convolved.
    env_sh: [[f32; 4]; 9],
}

/// A scene flattened for the path tracer (CPU side): triangles, BVH, materials.
#[derive(Debug, Default)]
pub struct Geometry {
    tris: Vec<GpuTri>,
    nodes: Vec<GpuNode>,
    materials: Vec<GpuMaterial>,
}

impl Geometry {
    pub fn triangles(&self) -> usize {
        self.tris.len()
    }
    pub fn nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn from_scene(scene: &Scene) -> Self {
        let mut tris = Vec::new();
        let mut materials = Vec::new();
        for draw in &scene.draws {
            if draw.mesh.topology != Topology::Triangles
                || !draw.switches.is_empty()
                || draw.material.transparency >= 1.0
            {
                continue;
            }
            // Several LOD levels would stack up; keep the finest only.
            if draw.lod.iter().any(|t| t.level != 0) {
                continue;
            }
            let m = &draw.material;
            let (metallic, roughness) = match &m.pbr {
                Some(p) => (p.metallic, p.roughness),
                // Blinn-Phong exponent n ≈ GGX roughness α with n = 2/α² − 2.
                None => (0.0, (2.0 / (m.shininess.max(0.0) * 128.0 + 2.0)).sqrt().sqrt()),
            };
            let (base, emissive) = if m.unlit { (Vec3::ZERO, m.emissive) } else { (m.diffuse, m.emissive) };
            let mat = materials.len() as u32;
            materials.push(GpuMaterial {
                base: base.extend(metallic).to_array(),
                emissive: emissive.extend(roughness.clamp(0.03, 1.0)).to_array(),
            });
            let to_world = draw.transform;
            let normal_m = Mat3::from_mat4(to_world).inverse().transpose();
            let flip = to_world.determinant() < 0.0;
            let v = &draw.mesh.vertices;
            for t in draw.mesh.indices.chunks_exact(3) {
                let mut idx = [t[0] as usize, t[1] as usize, t[2] as usize];
                if flip {
                    idx.swap(1, 2);
                }
                let p = idx.map(|i| to_world.transform_point3(Vec3::from(v[i].position)));
                let n = idx.map(|i| (normal_m * Vec3::from(v[i].normal)).normalize_or_zero());
                let mut tri = GpuTri { v: p.map(|p| p.extend(0.0).to_array()), n: n.map(|n| n.extend(0.0).to_array()) };
                tri.v[0][3] = f32::from_bits(mat);
                tris.push(tri);
            }
        }
        let nodes = build_bvh(&mut tris);
        Self { tris, nodes, materials }
    }
}

// --- BVH --------------------------------------------------------------------

fn tri_bounds(t: &GpuTri) -> (Vec3, Vec3) {
    let p = t.v.map(|v| Vec3::new(v[0], v[1], v[2]));
    (p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2]))
}

fn area(min: Vec3, max: Vec3) -> f32 {
    let d = (max - min).max(Vec3::ZERO);
    d.x * d.y + d.y * d.z + d.z * d.x
}

/// Binned SAH (12 bins per axis), leaves of at most 4 triangles. Reorders `tris`.
fn build_bvh(tris: &mut [GpuTri]) -> Vec<GpuNode> {
    let mut nodes = Vec::with_capacity(tris.len() * 2);
    if tris.is_empty() {
        nodes.push(GpuNode { min: [0.0; 3], index: 0, max: [0.0; 3], count: 0 });
        return nodes;
    }
    let bounds: Vec<(Vec3, Vec3)> = tris.iter().map(tri_bounds).collect();
    let mut order: Vec<usize> = (0..tris.len()).collect();
    build(&mut nodes, &bounds, &mut order, 0);
    let sorted: Vec<GpuTri> = order.iter().map(|&i| tris[i]).collect();
    tris.copy_from_slice(&sorted);
    nodes
}

fn build(nodes: &mut Vec<GpuNode>, bounds: &[(Vec3, Vec3)], order: &mut [usize], first: usize) -> usize {
    let me = nodes.len();
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    let (mut clo, mut chi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for &i in order.iter() {
        let (a, b) = bounds[i];
        lo = lo.min(a);
        hi = hi.max(b);
        let c = (a + b) * 0.5;
        clo = clo.min(c);
        chi = chi.max(c);
    }
    nodes.push(GpuNode { min: lo.to_array(), index: first as u32, max: hi.to_array(), count: order.len() as u32 });
    if order.len() <= 4 {
        return me;
    }
    const BINS: usize = 12;
    let mut best = (f32::MAX, 0usize, 0usize); // cost, axis, split bin
    let extent = chi - clo;
    for axis in 0..3 {
        if extent[axis] <= 1e-9 {
            continue;
        }
        let mut bin_lo = [Vec3::splat(f32::MAX); BINS];
        let mut bin_hi = [Vec3::splat(f32::MIN); BINS];
        let mut bin_n = [0usize; BINS];
        let bin_of = |c: f32| (((c - clo[axis]) / extent[axis] * BINS as f32) as usize).min(BINS - 1);
        for &i in order.iter() {
            let (a, b) = bounds[i];
            let k = bin_of((a[axis] + b[axis]) * 0.5);
            bin_lo[k] = bin_lo[k].min(a);
            bin_hi[k] = bin_hi[k].max(b);
            bin_n[k] += 1;
        }
        for split in 1..BINS {
            let side = |r: std::ops::Range<usize>| {
                let (mut l, mut h, mut n) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN), 0);
                for k in r {
                    l = l.min(bin_lo[k]);
                    h = h.max(bin_hi[k]);
                    n += bin_n[k];
                }
                (l, h, n)
            };
            let (l0, h0, n0) = side(0..split);
            let (l1, h1, n1) = side(split..BINS);
            if n0 == 0 || n1 == 0 {
                continue;
            }
            let cost = area(l0, h0) * n0 as f32 + area(l1, h1) * n1 as f32;
            if cost < best.0 {
                best = (cost, axis, split);
            }
        }
    }
    let leaf_cost = area(lo, hi) * order.len() as f32;
    let mid = if best.0 < leaf_cost || order.len() > 16 {
        if best.0 == f32::MAX {
            order.len() / 2 // all centroids equal: split in half
        } else {
            let (axis, split) = (best.1, best.2);
            let key = |i: &usize| {
                let (a, b) = bounds[*i];
                ((((a[axis] + b[axis]) * 0.5 - clo[axis]) / extent[axis] * 12.0) as usize).min(11) < split
            };
            let mut l = 0;
            for j in 0..order.len() {
                if key(&order[j]) {
                    order.swap(l, j);
                    l += 1;
                }
            }
            l
        }
    } else {
        return me;
    };
    let (left, right) = order.split_at_mut(mid);
    build(nodes, bounds, left, first);
    let r = build(nodes, bounds, right, first + mid);
    nodes[me].index = r as u32;
    nodes[me].count = 0;
    me
}

// --- GPU --------------------------------------------------------------------

/// The path tracer's GPU state for one scene and one image size.
#[derive(Debug)]
pub struct PathTracer {
    pipeline: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    accum: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    size: (u32, u32),
    frame: u32,
    lights: u32,
    tri_count: u32,
    pub output: wgpu::Texture,
}

impl PathTracer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, scene: &Scene, size: (u32, u32)) -> Self {
        use wgpu::util::DeviceExt;
        let geo = Geometry::from_scene(scene);
        let module = device.create_shader_module(wgpu::include_wgsl!("shaders/pathtrace.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("path tracer"),
            layout: None,
            module: &module,
            entry_point: Some("trace"),
            compilation_options: Default::default(),
            cache: None,
        });
        let storage = |label, bytes: &[u8]| {
            let bytes: Vec<u8> = if bytes.is_empty() { vec![0; 256] } else { bytes.to_vec() };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: &bytes,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let lights = gpu_lights(scene);
        let tris = storage("pt triangles", bytemuck::cast_slice(&geo.tris));
        let nodes = storage("pt bvh", bytemuck::cast_slice(&geo.nodes));
        let mats = storage("pt materials", bytemuck::cast_slice(&geo.materials));
        let light_buf = storage("pt lights", bytemuck::cast_slice(&lights));
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt params"),
            size: size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let accum = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt accumulation"),
            size: u64::from(size.0 * size.1) * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pt output"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = output.create_view(&Default::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("path tracer"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: tris.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: nodes.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: mats.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: light_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: accum.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&view) },
            ],
        });
        let _ = queue;
        log::info!("truth mode: {} triangles, {} BVH nodes, {} lights", geo.triangles(), geo.nodes(), lights.len());
        Self {
            pipeline,
            params,
            accum,
            bind_group,
            size,
            frame: 0,
            lights: lights.len() as u32,
            tri_count: geo.triangles() as u32,
            output,
        }
    }

    /// Samples per pixel so far.
    pub fn samples(&self) -> u32 {
        self.frame
    }

    /// Start over (the camera moved).
    pub fn reset(&mut self, queue: &wgpu::Queue) {
        self.frame = 0;
        queue.write_buffer(&self.accum, 0, &vec![0u8; self.accum.size() as usize]);
    }

    /// Add one sample per pixel and refresh `output`.
    pub fn record(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &OrbitCamera,
        exposure: f32,
        headlight: bool,
    ) {
        let aspect = self.size.0 as f32 / self.size.1.max(1) as f32;
        let view_proj: Mat4 = camera.projection(aspect) * camera.view();
        // Background colours are display values (as the rasterizer writes them); the tracer works in linear light.
        let srgb_to_linear = |c: f32| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
        let sky = scene.background.sky_colors.first().copied().unwrap_or(Vec3::ZERO);
        let sky = Vec3::new(srgb_to_linear(sky.x), srgb_to_linear(sky.y), srgb_to_linear(sky.z));
        let (env_on, env_sh) = match scene.environment.as_ref().map(crate::environment::prepare) {
            Some(Ok(p)) => (1, p.sh.map(|c| c.extend(0.0).to_array())),
            _ => (0, [[0.0; 4]; 9]),
        };
        let p = Params {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            eye: camera.eye().extend(1.0).to_array(),
            forward: camera.forward().extend(f32::from(u8::from(headlight))).to_array(),
            dims: [self.size.0, self.size.1, self.frame, self.lights],
            sky: sky.extend(exposure).to_array(),
            opts: [8, 1, env_on, self.tri_count],
            env_sh,
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        let mut pass = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("path trace"), timestamp_writes: None });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.size.0.div_ceil(8), self.size.1.div_ceil(8), 1);
        self.frame += 1;
    }
}

fn gpu_lights(scene: &Scene) -> Vec<GpuLight> {
    scene
        .lights
        .iter()
        .filter(|l| l.on)
        .map(|l| {
            let c = (l.color * l.intensity).extend(0.0).to_array();
            match l.kind {
                LightKind::Directional { direction } => GpuLight {
                    color: [c[0], c[1], c[2], 0.0],
                    position: [0.0; 4],
                    direction: direction.normalize_or(Vec3::NEG_Z).extend(0.0).to_array(),
                    atten: [1.0, 0.0, 0.0, 0.0],
                },
                LightKind::Point { location, attenuation, radius } => GpuLight {
                    color: [c[0], c[1], c[2], 1.0],
                    position: location.extend(radius).to_array(),
                    direction: [0.0, 0.0, -1.0, 0.0],
                    atten: attenuation.extend(0.0).to_array(),
                },
                LightKind::Spot { location, direction, attenuation, radius, beam_width, cut_off_angle } => GpuLight {
                    color: [c[0], c[1], c[2], 2.0],
                    position: location.extend(radius).to_array(),
                    direction: direction.normalize_or(Vec3::NEG_Z).extend(beam_width).to_array(),
                    atten: attenuation.extend(cut_off_angle).to_array(),
                },
            }
        })
        .collect()
}

/// Render `spp` samples per pixel of `scene` from `camera` into an image (blocking).
pub fn render(
    gpu: &crate::Gpu,
    scene: &Scene,
    camera: &OrbitCamera,
    size: (u32, u32),
    spp: u32,
    exposure: f32,
    headlight: bool,
) -> Result<image::RgbaImage, crate::headless::ReadbackError> {
    let mut pt = PathTracer::new(&gpu.device, &gpu.queue, scene, size);
    // A few samples per submission keeps each command buffer short (drivers time out long ones).
    let mut left = spp.max(1);
    while left > 0 {
        let n = left.min(8);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        for _ in 0..n {
            pt.record(&gpu.queue, &mut encoder, scene, camera, exposure, headlight);
        }
        gpu.queue.submit([encoder.finish()]);
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        left -= n;
    }
    crate::headless::read_texture(gpu, &pt.output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> GpuTri {
        GpuTri { v: [a, b, c].map(|p| [p[0], p[1], p[2], 0.0]), n: [[0.0, 0.0, 1.0, 0.0]; 3] }
    }

    #[test]
    fn the_shader_parses_and_validates() {
        let m = naga::front::wgsl::parse_str(include_str!("shaders/pathtrace.wgsl")).unwrap_or_else(|e| panic!("{e}"));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn the_bvh_holds_every_triangle_once_inside_its_bounds() {
        let mut tris: Vec<GpuTri> = (0..1000)
            .map(|i| {
                let x = (i % 10) as f32;
                let y = ((i / 10) % 10) as f32;
                let z = (i / 100) as f32;
                tri([x, y, z], [x + 0.5, y, z], [x, y + 0.5, z + 0.2])
            })
            .collect();
        let nodes = build_bvh(&mut tris);
        let mut seen = vec![0u32; tris.len()];
        let mut stack = vec![0usize];
        while let Some(n) = stack.pop() {
            let node = nodes[n];
            if node.count > 0 {
                for t in node.index..node.index + node.count {
                    seen[t as usize] += 1;
                    let (a, b) = tri_bounds(&tris[t as usize]);
                    assert!(a.cmpge(Vec3::from(node.min) - 1e-5).all() && b.cmple(Vec3::from(node.max) + 1e-5).all());
                }
            } else {
                stack.push(n + 1);
                stack.push(node.index as usize);
            }
        }
        assert!(seen.iter().all(|&s| s == 1), "every triangle in exactly one leaf");
        assert!(nodes.len() < tris.len(), "leaves hold several triangles: {} nodes", nodes.len());
    }
}
