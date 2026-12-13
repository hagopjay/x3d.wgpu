//! Particle-mesh gravity in a periodic box, on the GPU: cloud-in-cell deposit,
//! a 3-D FFT in workgroup memory, the Poisson kernel, a centred-difference
//! force and a kick-drift-kick step. The long-range half of a tree/mesh or
//! P³M code. Cosmology stays with the caller: [`ParticleMesh::step`] takes the
//! two kick coefficients and the drift factor, so the same kernels run any
//! expansion history (or none).

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct U {
    n: u32,
    np: u32,
    box_len: f32,
    drift: f32,
    coef0: f32,
    coef1: f32,
    _pad: [f32; 2],
}

#[derive(Debug)]
struct Pending {
    buffer: wgpu::Buffer,
    bytes: u64,
    state: Arc<AtomicU8>,
}

#[derive(Debug)]
pub struct ParticleMesh {
    n: u32,
    np: u32,
    box_len: f32,
    uniform: wgpu::Buffer,
    x: wgpu::Buffer,
    p: wgpu::Buffer,
    rho: wgpu::Buffer,
    grid: wgpu::Buffer,
    bind: wgpu::BindGroup,
    pipes: Pipes,
    pending: Option<Pending>,
}

#[derive(Debug)]
struct Pipes {
    deposit: wgpu::ComputePipeline,
    contrast: wgpu::ComputePipeline,
    fft: [wgpu::ComputePipeline; 3],
    ifft: [wgpu::ComputePipeline; 3],
    green: [wgpu::ComputePipeline; 2],
    gradient: wgpu::ComputePipeline,
    kick: wgpu::ComputePipeline,
    drift: wgpu::ComputePipeline,
}

/// One particle per cell (`np = n³`) is what the density contrast assumes.
pub const MAX_N: u32 = 128;

impl ParticleMesh {
    /// `x` and `p` hold 3 floats per particle (position in `[0, box_len)`, momentum).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        n: u32,
        box_len: f32,
        x: &[f32],
        p: &[f32],
    ) -> Result<Self, String> {
        if !n.is_power_of_two() || !(4..=MAX_N).contains(&n) {
            return Err(format!("the grid must be a power of two from 4 to {MAX_N}, not {n}"));
        }
        let np = (x.len() / 3) as u32;
        if np != n * n * n || p.len() != x.len() {
            return Err(format!("{n}³ grid needs {} particles with momenta, got {np}", n * n * n));
        }
        if device.limits().max_storage_buffers_per_shader_stage < 6 {
            return Err("this GPU binds too few storage buffers".into());
        }
        use wgpu::util::DeviceExt;
        let cells = u64::from(n).pow(3);
        let four = |a: &[f32]| -> Vec<f32> { a.chunks(3).flat_map(|c| [c[0], c[1], c[2], 0.0]).collect() };
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let init = |label, contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: storage,
            })
        };
        let empty = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: storage,
                mapped_at_creation: false,
            })
        };
        let xb = init("pm x", bytemuck::cast_slice(&four(x)));
        let pb = init("pm p", bytemuck::cast_slice(&four(p)));
        let rho = empty("pm rho", cells * 4);
        let grid = empty("pm grid", cells * 8);
        let force = empty("pm force", cells * 16);
        // Twiddles in f64, rounded once: the GPU's own sin and cos are looser than f32.
        let tw: Vec<f32> = (0..n / 2)
            .flat_map(|k| {
                let t = -2.0 * std::f64::consts::PI * f64::from(k) / f64::from(n);
                [t.cos() as f32, t.sin() as f32]
            })
            .collect();
        let twb = init("pm twiddles", bytemuck::cast_slice(&tw));
        let u = U { n, np, box_len, drift: 0.0, coef0: 0.0, coef1: 0.0, _pad: [0.0; 2] };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pm uniform"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let _ = queue;

        use wgpu::{BufferBindingType as B, ShaderStages as S};
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: S::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let rw = B::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pm"),
            entries: &[
                entry(0, B::Uniform),
                entry(1, rw),
                entry(2, rw),
                entry(3, rw),
                entry(4, rw),
                entry(5, rw),
                entry(6, B::Storage { read_only: true }),
            ],
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pm"),
            layout: &layout,
            entries: &[&uniform, &xb, &pb, &rho, &grid, &force, &twb]
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
                .collect::<Vec<_>>(),
        });
        let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/pm.wgsl"));
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pm"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipe = |e: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(e),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(e),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipes = Pipes {
            deposit: pipe("deposit"),
            contrast: pipe("contrast"),
            fft: [pipe("fft_x"), pipe("fft_y"), pipe("fft_z")],
            ifft: [pipe("ifft_x"), pipe("ifft_y"), pipe("ifft_z")],
            green: [pipe("green0"), pipe("green1")],
            gradient: pipe("gradient"),
            kick: pipe("kick"),
            drift: pipe("drift"),
        };
        Ok(Self { n, np, box_len, uniform, x: xb, p: pb, rho, grid, bind, pipes, pending: None })
    }

    pub fn grid_side(&self) -> u32 {
        self.n
    }

    pub fn particles(&self) -> u32 {
        self.np
    }

    pub fn box_len(&self) -> f32 {
        self.box_len
    }

    fn per_cell(&self) -> (u32, u32) {
        let groups = (self.n * self.n * self.n).div_ceil(64);
        (groups.min(65535), groups.div_ceil(65535))
    }

    fn transform(&self, pass: &mut wgpu::ComputePass<'_>, inverse: bool) {
        let lines = self.n * self.n;
        for p in if inverse { &self.pipes.ifft } else { &self.pipes.fft } {
            pass.set_pipeline(p);
            pass.dispatch_workgroups(lines.min(65535), lines.div_ceil(65535), 1);
        }
    }

    /// Mesh force times `coef` added to every momentum (`which` picks the coefficient slot).
    fn kick(&self, encoder: &mut wgpu::CommandEncoder, which: usize) {
        encoder.clear_buffer(&self.rho, 0, None);
        let mut pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pm kick"), timestamp_writes: None });
        pass.set_bind_group(0, &self.bind, &[]);
        let parts = self.np.div_ceil(64);
        let (cx, cy) = self.per_cell();
        pass.set_pipeline(&self.pipes.deposit);
        pass.dispatch_workgroups(parts, 1, 1);
        pass.set_pipeline(&self.pipes.contrast);
        pass.dispatch_workgroups(cx, cy, 1);
        self.transform(&mut pass, false);
        pass.set_pipeline(&self.pipes.green[which]);
        pass.dispatch_workgroups(cx, cy, 1);
        self.transform(&mut pass, true);
        pass.set_pipeline(&self.pipes.gradient);
        pass.dispatch_workgroups(cx, cy, 1);
        pass.set_pipeline(&self.pipes.kick);
        pass.dispatch_workgroups(parts, 1, 1);
    }

    /// One kick-drift-kick step. `kicks` are the two coefficients (the Poisson
    /// constant times each half-step's time weight, e.g. −1.5 Ωm/a · w), `drift`
    /// multiplies momentum into displacement.
    pub fn step(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, kicks: [f32; 2], drift: f32) {
        let u = U {
            n: self.n,
            np: self.np,
            box_len: self.box_len,
            drift,
            coef0: kicks[0],
            coef1: kicks[1],
            _pad: [0.0; 2],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pm step") });
        if kicks[0] != 0.0 {
            self.kick(&mut encoder, 0);
        }
        {
            let mut pass = encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pm drift"), timestamp_writes: None });
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.pipes.drift);
            pass.dispatch_workgroups(self.np.div_ceil(64), 1, 1);
        }
        if kicks[1] != 0.0 {
            self.kick(&mut encoder, 1);
        }
        queue.submit([encoder.finish()]);
    }

    /// Replace the grid with `data` (re, im per cell) and transform it in place; for tests of the FFT alone.
    pub fn fft_grid(&self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[[f32; 2]], inverse: bool) {
        queue.write_buffer(&self.grid, 0, bytemuck::cast_slice(data));
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.bind, &[]);
            self.transform(&mut pass, inverse);
        }
        queue.submit([encoder.finish()]);
    }

    /// Start a copy of positions and momenta (4 floats each), or of the grid with `grid`.
    pub fn request(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: bool) -> bool {
        if self.pending.is_some() {
            return false;
        }
        let half = u64::from(self.np) * 16;
        let bytes = if grid { u64::from(self.n).pow(3) * 8 } else { half * 2 };
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pm readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        if grid {
            encoder.copy_buffer_to_buffer(&self.grid, 0, &buffer, 0, bytes);
        } else {
            encoder.copy_buffer_to_buffer(&self.x, 0, &buffer, 0, half);
            encoder.copy_buffer_to_buffer(&self.p, 0, &buffer, half, half);
        }
        queue.submit([encoder.finish()]);
        let state = Arc::new(AtomicU8::new(0));
        let done = state.clone();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            done.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release);
        });
        self.pending = Some(Pending { buffer, bytes, state });
        true
    }

    /// The copy asked for with [`ParticleMesh::request`], once it has arrived.
    pub fn poll(&mut self) -> Option<Vec<f32>> {
        let state = self.pending.as_ref()?.state.load(Ordering::Acquire);
        if state == 0 {
            return None;
        }
        let p = self.pending.take()?;
        if state == 2 {
            return Some(Vec::new());
        }
        let view = p.buffer.slice(..p.bytes).get_mapped_range().ok()?;
        Some(bytemuck::cast_slice(&view).to_vec())
    }
}
