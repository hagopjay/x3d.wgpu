//! Two-phase Hi-Z occlusion culling, on top of GPU frustum culling (`--cull occlusion`).
//!
//! 🎨 Frustum culling skips what is outside the view; occlusion culling also skips what is
//! *behind* something. The classic way to do it on the GPU without a frame of lag or popping:
//!
//! 1. **Phase 1** draws the opaque draws that are in view and were visible last frame.
//! 2. Their depth becomes a **Hi-Z pyramid**: mip *L* keeps, per texel, the farthest depth under
//!    it, so one load answers "is anything nearer than this here?" for a whole screen region.
//! 3. Every draw in view is tested against it: its bounding box's nearest depth behind the
//!    pyramid's farthest over its footprint means hidden. **Phase 2** draws the visible ones phase 1
//!    did not (newly uncovered, and every transparent one), and the test's answer is next frame's
//!    "visible last frame".
//!
//! Phase 2 draws everything that is visible in the final depth, so the picture equals the
//! frustum-culled one; only the work changes. Needs the depth buffer as a texture and compute.

use crate::cull::GpuCull;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    view_proj: [[f32; 4]; 4],
    hiz: [u32; 4],
}

#[derive(Debug)]
struct Pyramid {
    size: (u32, u32),
    mips: u32,
    /// One storage view per mip (written by seed / reduce) and the sampled one below it.
    reduce_groups: Vec<wgpu::BindGroup>,
    seed_out: wgpu::TextureView,
}

#[derive(Debug)]
pub struct Occlusion {
    split: wgpu::ComputePipeline,
    seed: wgpu::ComputePipeline,
    reduce: wgpu::ComputePipeline,
    occlude: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    state: wgpu::Buffer,
    phase1: wgpu::Buffer,
    args2: wgpu::Buffer,
    split_group: wgpu::BindGroup,
    count: u32,
    pyramid: Option<Pyramid>,
    occlude_group: Option<wgpu::BindGroup>,
}

impl Occlusion {
    /// `index_counts[i]` for draw i, as given to [`GpuCull::set_scene`]; `cull` must hold that scene.
    pub fn new(device: &wgpu::Device, samples: u32, cull: &GpuCull, index_counts: &[[u32; 2]]) -> Option<Self> {
        cull.spheres.as_ref()?;
        let args1 = cull.args.as_ref()?;
        let depth_type = if samples > 1 { "texture_depth_multisampled_2d" } else { "texture_depth_2d" };
        let source = include_str!("shaders/occlusion.wgsl")
            .replace("DEPTH_TYPE", depth_type)
            .replace("SAMPLES", &format!("{}", samples.max(1)));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("occlusion.wgsl"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (split, seed, reduce, occlude) =
            (pipeline("split"), pipeline("seed"), pipeline("reduce"), pipeline("occlude"));
        use wgpu::util::DeviceExt;
        let n = index_counts.len().max(1);
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let mut args = vec![0u32; n * 5];
        for (i, &[c, first]) in index_counts.iter().enumerate() {
            args[i * 5] = c;
            args[i * 5 + 4] = first;
        }
        let init = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let args2 = init(
            "indirect args (phase 2)",
            bytemuck::cast_slice(&args),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        );
        let zeros = vec![0u32; n];
        let state = init("occlusion state", bytemuck::cast_slice(&zeros), storage);
        let phase1 = init("phase 1 draws", bytemuck::cast_slice(&zeros), storage);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("occlusion params"),
            size: size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let split_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("occlusion split"),
            layout: &split.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: args1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: state.as_entire_binding() },
            ],
        });
        Some(Self {
            split,
            seed,
            reduce,
            occlude,
            params,
            state,
            phase1,
            args2,
            split_group,
            count: index_counts.len() as u32,
            pyramid: None,
            occlude_group: None,
        })
    }

    /// The indirect arguments phase 2 draws with.
    pub fn args2(&self) -> &wgpu::Buffer {
        &self.args2
    }

    /// After the frustum pass: keep in args1 only what was visible last frame. `phase1[i]` is 1
    /// for each draw the first scene pass will issue from args1.
    #[allow(clippy::too_many_arguments)]
    pub fn record_split(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        cull: &GpuCull,
        phase1: &[u32],
        view_proj: glam::Mat4,
        size: (u32, u32),
    ) {
        self.ensure_pyramid(device, cull, size);
        let p = self.pyramid.as_ref().map_or(1, |p| p.mips);
        let params = Params { view_proj: view_proj.to_cols_array_2d(), hiz: [size.0, size.1, p, self.count] };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.phase1, 0, bytemuck::cast_slice(&phase1[..phase1.len().min(self.count as usize)]));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("occlusion split"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.split);
        pass.set_bind_group(0, &self.split_group, &[]);
        pass.dispatch_workgroups(self.count.div_ceil(64).max(1), 1, 1);
    }

    fn ensure_pyramid(&mut self, device: &wgpu::Device, cull: &GpuCull, size: (u32, u32)) {
        if self.pyramid.as_ref().is_some_and(|p| p.size == size) {
            return;
        }
        let mips = 32 - size.0.max(size.1).max(1).leading_zeros();
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hi-z"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mip = |m| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: m,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let reduce_groups = (1..mips)
            .map(|m| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("hi-z reduce"),
                    layout: &self.reduce.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&mip(m)) },
                        wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&mip(m - 1)) },
                    ],
                })
            })
            .collect();
        let full = texture.create_view(&Default::default());
        let (Some(spheres), Some(args1)) = (cull.spheres.as_ref(), cull.args.as_ref()) else { return };
        let counter = cull.counter();
        self.occlude_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("occlusion test"),
            layout: &self.occlude.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: spheres.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: args1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.args2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.state.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.phase1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: counter.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&full) },
            ],
        }));
        self.pyramid = Some(Pyramid { size, mips, reduce_groups, seed_out: mip(0) });
    }

    /// Between the two scene passes: build the Hi-Z from phase 1's depth and decide phase 2.
    pub fn record_test(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, depth: &wgpu::TextureView) {
        let (Some(p), Some(group)) = (&self.pyramid, &self.occlude_group) else { return };
        let seed_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hi-z seed"),
            layout: &self.seed.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&p.seed_out) },
            ],
        });
        let mut pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hi-z"), timestamp_writes: None });
        pass.set_pipeline(&self.seed);
        pass.set_bind_group(0, &seed_group, &[]);
        pass.dispatch_workgroups(p.size.0.div_ceil(8), p.size.1.div_ceil(8), 1);
        pass.set_pipeline(&self.reduce);
        for (m, g) in p.reduce_groups.iter().enumerate() {
            let (w, h) = ((p.size.0 >> (m + 1)).max(1), (p.size.1 >> (m + 1)).max(1));
            pass.set_bind_group(0, g, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        pass.set_pipeline(&self.occlude);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(self.count.div_ceil(64).max(1), 1, 1);
    }
}
