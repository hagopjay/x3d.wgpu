//! Compute ROUTEs (project extension, S4): a `Script` whose `url` is WGSL is a
//! compute kernel. An event routed into one of its trigger fields dispatches it
//! on the GPU, in the same timestamp, like any other Script event.
//!
//! ```xml
//! <Script DEF='Gravity' url='"gravity.wgsl"'>
//!   <field name='dt' type='SFFloat' accessType='inputOutput' value='0.001'/>
//!   <field name='tick' type='SFTime' accessType='inputOnly'/>
//!   <field name='done' type='SFTime' accessType='outputOnly'/>
//!   <MetadataString name='bind' value='"Cloud" "positions" "rw"'/>
//!   <MetadataString name='entries' value='"kick" "drift" "kick"'/>
//! </Script>
//! <ROUTE fromNode='Clock' fromField='time' toNode='Gravity' toField='tick'/>
//! ```
//!
//! **Kernel ABI v0** (all in `@group(0)`):
//! - `@binding(0) var<uniform> u: array<vec4f, 16>`:
//!   - `u[0].x` is the element count of the first bind;
//!   - `u[1]…` are the Script's SFFloat, SFInt32, SFBool and SFVec3f fields in
//!     declaration order, one vec4 each.
//! - `@binding(1…)` is one `array<f32>` per `bind`, flattened (a vec3 is 3 floats):
//!   - `read_write` for `rw`, `read` for `r`.
//! - Each trigger dispatches the `entries` in order, `@workgroup_size(64)`,
//!   ceil(count / 64) groups each.
//!
//! A field of type SFTime with accessType inputOnly is a trigger. An SFTime
//! outputOnly field named `done` sends the trigger's time after the dispatch.
//! Binds may name a GaussianSplats `positions`, `velocity` or `mass`.
//!
//! A kernel whose WGSL or bindings do not validate is refused, with the reason in
//! [`ComputeHost::receipt`]; the scene goes on without it.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use x3d_scene::Scene;
use x3d_scene::runtime::{ScriptHost, Value};
use x3d_scene::scene::{ScriptDecl, ScriptField};

const SLOTS: usize = 16;

struct Bound {
    field: String,
    splat: u32,
    buffer: wgpu::Buffer,
    floats: usize,
}

struct Kernel {
    anim: u32,
    def: String,
    fields: Vec<ScriptField>,
    slots: [[f32; 4]; SLOTS],
    count: u32,
    uniform: wgpu::Buffer,
    group: wgpu::BindGroup,
    entries: Vec<wgpu::ComputePipeline>,
    binds: Vec<Bound>,
    dispatches: u64,
}

/// Runs a scene's WGSL Scripts. Use it as the `ScriptHost` of `Scene::advance_with`.
pub struct ComputeHost {
    device: wgpu::Device,
    queue: wgpu::Queue,
    kernels: Vec<Kernel>,
    /// Kernels refused at load, with the reason.
    pub receipt: Vec<String>,
}

impl std::fmt::Debug for ComputeHost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let defs: Vec<&str> = self.kernels.iter().map(|k| k.def.as_str()).collect();
        f.debug_struct("ComputeHost").field("kernels", &defs).field("receipt", &self.receipt).finish()
    }
}

fn numeric(f: &ScriptField) -> bool {
    matches!(f.ty.as_str(), "SFFloat" | "SFInt32" | "SFBool" | "SFVec3f")
}

fn slot_of(ty: &str, v: Value) -> Option<[f32; 4]> {
    Some(match (ty, v) {
        ("SFFloat", Value::Float(x)) => [x, 0.0, 0.0, 0.0],
        ("SFInt32", Value::Int(x)) => [x as f32, 0.0, 0.0, 0.0],
        ("SFBool", Value::Bool(b)) => [f32::from(u8::from(b)), 0.0, 0.0, 0.0],
        ("SFVec3f", Value::Vec3(p)) => [p.x, p.y, p.z, 0.0],
        _ => return None,
    })
}

fn parse_slot(f: &ScriptField) -> [f32; 4] {
    let mut out = [0.0; 4];
    let words = f.value.split(|c: char| c.is_whitespace() || c == ',').filter(|w| !w.is_empty());
    for (o, w) in out.iter_mut().zip(words) {
        *o = match w {
            "true" | "TRUE" => 1.0,
            "false" | "FALSE" => 0.0,
            w => w.parse().unwrap_or(0.0),
        };
    }
    out
}

fn bound_floats(scene: &Scene, splat: u32, field: &str) -> Vec<f32> {
    let Some(s) = scene.splats.get(splat as usize) else { return Vec::new() };
    match field {
        "positions" => s.position.iter().flat_map(glam::Vec3::to_array).collect(),
        "velocity" => {
            let mut v: Vec<f32> = s.velocity.iter().flat_map(glam::Vec3::to_array).collect();
            v.resize(s.position.len() * 3, 0.0);
            v
        }
        "mass" => s.mass.clone(),
        _ => Vec::new(),
    }
}

impl ComputeHost {
    /// Build every WGSL Script of `scene`. `load(url)` returns the WGSL text of a url (the first that loads wins).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        mut load: impl FnMut(&str) -> Option<String>,
    ) -> Self {
        let mut me = Self { device: device.clone(), queue: queue.clone(), kernels: Vec::new(), receipt: Vec::new() };
        // Deform Scripts (`MetadataString name='deform'`) belong to the renderer (deform.rs), not here.
        for decl in scene.scripts.iter().filter(|d| d.is_wgsl() && !d.meta.iter().any(|(n, _)| n == "deform")) {
            match me.kernel(scene, decl, &mut load) {
                Ok(k) => me.kernels.push(k),
                Err(e) => me.receipt.push(format!("Script {}: refused: {e}", decl.def)),
            }
        }
        me
    }

    fn kernel(
        &self,
        scene: &Scene,
        decl: &ScriptDecl,
        load: &mut impl FnMut(&str) -> Option<String>,
    ) -> Result<Kernel, String> {
        let device = &self.device;
        let source = decl.url.iter().find_map(|u| load(u.trim())).ok_or("no url loaded")?;
        let entries: Vec<String> = decl
            .meta
            .iter()
            .find(|(n, _)| n == "entries")
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| vec!["main".into()]);
        if decl.binds.is_empty() {
            return Err("no bind".into());
        }
        let mut slots = [[0.0f32; 4]; SLOTS];
        let numbers: Vec<&ScriptField> = decl.fields.iter().filter(|f| numeric(f)).collect();
        if numbers.len() >= SLOTS {
            return Err(format!("{} numeric fields; the uniform holds {}", numbers.len(), SLOTS - 1));
        }
        for (i, f) in numbers.iter().enumerate() {
            slots[i + 1] = parse_slot(f);
        }
        let mut binds = Vec::new();
        for b in &decl.binds {
            let splat = b.splat.ok_or_else(|| format!("bind {} is not to a GaussianSplats", b.field))?;
            let data = bound_floats(scene, splat, &b.field);
            if data.is_empty() {
                return Err(format!("bind {}: no data", b.field));
            }
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{} {}", decl.def, b.field)),
                size: (data.len() * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&data));
            binds.push(Bound { field: b.field.clone(), splat, buffer, floats: data.len() });
        }
        let first = &decl.binds[0];
        let count = (binds[0].floats / if first.field == "mass" { 1 } else { 3 }) as u32;
        slots[0][0] = count as f32;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&decl.def),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let mut layout_entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        for (i, b) in decl.binds.iter().enumerate() {
            layout_entries.push(wgpu::BindGroupLayoutEntry {
                binding: i as u32 + 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: !b.writable },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&decl.def),
            entries: &layout_entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&decl.def),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });
        let pipelines: Vec<wgpu::ComputePipeline> = entries
            .iter()
            .map(|e| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(&format!("{} {e}", decl.def)),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(e),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{} uniform", decl.def)),
            size: (SLOTS * 16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut group_entries = vec![wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }];
        for (i, b) in binds.iter().enumerate() {
            group_entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: b.buffer.as_entire_binding() });
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&decl.def),
            layout: &bind_layout,
            entries: &group_entries,
        });
        if let Some(e) = crate::gpu::scope_error(scope.pop()) {
            return Err(e.to_string());
        }
        Ok(Kernel {
            anim: decl.anim,
            def: decl.def.clone(),
            fields: decl.fields.clone(),
            slots,
            count,
            uniform,
            group,
            entries: pipelines,
            binds,
            dispatches: 0,
        })
    }

    /// Kernels that loaded.
    pub fn running(&self) -> usize {
        self.kernels.len()
    }

    /// How many times the kernel of Script `def` has been dispatched.
    pub fn dispatches(&self, def: &str) -> u64 {
        self.kernels.iter().find(|k| k.def == def).map_or(0, |k| k.dispatches)
    }

    fn dispatch(&mut self, k: usize) {
        let k = &mut self.kernels[k];
        self.queue.write_buffer(&k.uniform, 0, bytemuck::cast_slice(&k.slots));
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(&k.def) });
        {
            let mut pass = encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(&k.def), timestamp_writes: None });
            pass.set_bind_group(0, &k.group, &[]);
            for p in &k.entries {
                pass.set_pipeline(p);
                pass.dispatch_workgroups(k.count.div_ceil(64), 1, 1);
            }
        }
        self.queue.submit([encoder.finish()]);
        k.dispatches += 1;
    }

    /// The current GPU contents of Script `def`'s bind to `field` (waits for the GPU).
    pub fn read(&self, def: &str, field: &str) -> Option<Vec<f32>> {
        let k = self.kernels.iter().find(|k| k.def == def)?;
        let b = k.binds.iter().find(|b| b.field == field)?;
        let bytes = (b.floats * 4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compute readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&b.buffer, 0, &staging, 0, bytes);
        self.queue.submit([encoder.finish()]);
        let state = Arc::new(AtomicU8::new(0));
        let done = state.clone();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| done.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release));
        self.device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        if state.load(Ordering::Acquire) != 1 {
            return None;
        }
        let view = staging.slice(..).get_mapped_range().ok()?;
        Some(bytemuck::cast_slice(&view).to_vec())
    }

    /// Copy every writable splat bind back into the scene (positions, velocities), so
    /// the scene, and a renderer given it again, sees what the kernels did.
    pub fn write_back(&self, scene: &mut Scene) {
        for k in &self.kernels {
            for b in &k.binds {
                let Some(data) = self.read(&k.def, &b.field) else { continue };
                let Some(s) = scene.splats.get_mut(b.splat as usize) else { continue };
                let vecs = || data.chunks_exact(3).map(|c| glam::Vec3::new(c[0], c[1], c[2])).collect();
                match b.field.as_str() {
                    "positions" => s.position = vecs(),
                    "velocity" => s.velocity = vecs(),
                    _ => {}
                }
            }
        }
    }
}

impl ScriptHost for ComputeHost {
    fn take_pending(&mut self) -> Vec<(u32, String, Value)> {
        Vec::new()
    }

    fn event(&mut self, node: u32, field: &str, value: Value, now: f64) -> Vec<(String, Value)> {
        let Some(k) = self.kernels.iter().position(|k| k.anim == node) else { return Vec::new() };
        let name = x3d_scene::runtime::field_name(field);
        let kernel = &mut self.kernels[k];
        let numbers: Vec<&ScriptField> = kernel.fields.iter().filter(|f| numeric(f)).collect();
        if let Some(i) =
            numbers.iter().position(|f| f.name == name && f.access != "outputOnly" && f.access != "initializeOnly")
        {
            if let Some(s) = slot_of(&numbers[i].ty, value) {
                kernel.slots[i + 1] = s;
            }
            return Vec::new();
        }
        let trigger = kernel.fields.iter().any(|f| f.name == name && f.ty == "SFTime" && f.access == "inputOnly");
        if !trigger {
            return Vec::new();
        }
        let done = kernel.fields.iter().any(|f| f.name == "done" && f.ty == "SFTime" && f.access == "outputOnly");
        self.dispatch(k);
        if done { vec![("done".to_owned(), Value::Time(now))] } else { Vec::new() }
    }
}
