//! Clustered lighting: lights past the 16 that fit in the frame uniform.
//!
//! 🎨 Looping over every light in every pixel stops scaling at a few dozen. Instead the view is cut
//! into a 16 × 9 × 24 grid of *froxels* (screen tiles × depth slices spaced evenly in log depth);
//! a compute pass (`shaders/cluster.wgsl`) lists, for each froxel, the lights whose range reaches
//! it, and a pixel loops only over its own froxel's list. The first 16 lights (the headlight,
//! shadow casters, scoped lights) keep the uniform path; every further *global* point or spot
//! light goes here, up to [`MAX_EXTRA`]. Extra lights cast no shadows and ignore X3D scoping.
//!
//! Needs storage buffers in the fragment stage, so the WebGL2 budget compiles the scene shader
//! without its `#cluster` blocks (see [`scene_source`]) and keeps the old 16-light cap.

use glam::Mat4;

use crate::uniforms::GpuLight;

pub const DIMS: [u32; 3] = [16, 9, 24];
/// Lights one cluster lists (must match CLUSTER_MAX in the shaders).
pub const CLUSTER_MAX: u32 = 96;
/// Extra lights the buffer holds.
pub const MAX_EXTRA: usize = 4096;

const CLUSTERS: u32 = DIMS[0] * DIMS[1] * DIMS[2];

/// The scene shader for a renderer with (`clustered`) or without clustered lighting:
/// the text between `// #cluster` and `// #end` lines is kept or dropped.
pub fn scene_source(source: &str, clustered: bool) -> String {
    if clustered {
        return source.to_owned();
    }
    let mut out = String::with_capacity(source.len());
    let mut skip = false;
    for line in source.lines() {
        match line.trim() {
            "// #cluster" => skip = true,
            "// #end" => skip = false,
            _ if !skip => {
                out.push_str(line);
                out.push('\n');
            }
            _ => {}
        }
    }
    out
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    view: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    dims: [u32; 4],
    z: [f32; 4],
}

#[derive(Debug)]
pub struct Clusters {
    pipeline: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    pub lights: wgpu::Buffer,
    pub grid: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    count: u32,
}

impl Clusters {
    pub fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::include_wgsl!("shaders/cluster.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("light clusters"),
            layout: None,
            module: &module,
            entry_point: Some("build"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let params = buffer(
            "cluster params",
            size_of::<Params>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let lights = buffer("extra lights", (MAX_EXTRA * size_of::<GpuLight>()) as u64, storage);
        let grid = buffer("light clusters", u64::from(CLUSTERS * (CLUSTER_MAX + 1)) * 4, storage);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light clusters"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: grid.as_entire_binding() },
            ],
        });
        Self { pipeline, params, lights, grid, bind_group, count: 0 }
    }

    /// Upload this frame's extra lights (world space) and record the pass that bins them.
    /// Returns how many were kept.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        extra: &[GpuLight],
        view: Mat4,
        proj: Mat4,
        near: f32,
        far: f32,
    ) -> u32 {
        let n = extra.len().min(MAX_EXTRA);
        self.count = n as u32;
        if n == 0 {
            return 0;
        }
        queue.write_buffer(&self.lights, 0, bytemuck::cast_slice(&extra[..n]));
        let p = Params {
            view: view.to_cols_array_2d(),
            inv_proj: proj.inverse().to_cols_array_2d(),
            dims: [DIMS[0], DIMS[1], DIMS[2], n as u32],
            z: [near, far, (far / near.max(1e-6)).max(1.0001).ln(), 0.0],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        let mut pass = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("light clusters"), timestamp_writes: None });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(CLUSTERS.div_ceil(64), 1, 1);
        self.count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stripping_the_cluster_blocks() {
        let src = "a\n// #cluster\nb\n// #end\nc\n";
        assert_eq!(scene_source(src, false), "a\nc\n");
        assert_eq!(scene_source(src, true), src);
    }

    #[test]
    fn both_scene_shader_variants_parse() {
        for clustered in [false, true] {
            let s = scene_source(crate::renderer::BUILTIN_SHADER, clustered);
            let m = naga::front::wgsl::parse_str(&s).unwrap_or_else(|e| panic!("clustered={clustered}: {e}"));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("clustered={clustered}: {e:?}"));
        }
    }
}
