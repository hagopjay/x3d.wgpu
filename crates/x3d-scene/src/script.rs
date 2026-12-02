//! Wasm Script guests (project extension, spike). Feature `wasm-script`.
//!
//! A `Script` whose `url` is Wasm runs in its own interpreter instance
//! (wasmi) with its own linear memory. The guest never sees the host's
//! memory: bound data is **copied** into the guest before each tick and back
//! after it, and events cross as small copies through a scratch buffer.
//! Every call runs on a fuel budget; a guest that spends it is suspended and
//! the frame goes on. Anything refused or stopped is written to a receipt.
//!
//! Guest ABI v0 (see `guests/boids/src/lib.rs`):
//! exports `memory`, `x3d_buffer(slot) -> ptr`, `x3d_scratch() -> ptr`,
//! `x3d_init(n: i32, seed: i64)`, `x3d_event(field: i32, len: i32)`,
//! `x3d_tick(dt: f32)`; imports `x3d.emit(field: i32, ptr: i32, len: i32)`.
//! Field numbers are the Script's `<field>`s in declaration order; values are
//! f32 lists (SFBool 0/1, SFTime truncated to f32 in v0).

use glam::Vec3;
use wasmi::{Caller, Config, Engine, Extern, Linker, Memory, Module, Store, TypedFunc};

use crate::runtime::{AnimNode, Changes, Local, ScriptHost, Target, Value};
use crate::scene::{Scene, ScriptDecl, ScriptField};

/// Fuel one guest call may spend before it is stopped (wasmi counts roughly one unit per instruction).
pub const DEFAULT_BUDGET: u64 = 50_000_000;

#[derive(Debug, Default)]
struct Outbox {
    /// (field number, values) sent with `emit` during the current call.
    sent: Vec<(i32, Vec<f32>)>,
    /// Out-of-bounds pointers seen in `emit`.
    bad: u32,
}

struct Guest {
    anim: u32,
    def: String,
    fields: Vec<ScriptField>,
    binds: Vec<crate::scene::ScriptBind>,
    store: Store<Outbox>,
    memory: Memory,
    buffer: u32,
    scratch: u32,
    event: TypedFunc<(i32, i32), ()>,
    tick: TypedFunc<f32, ()>,
    suspended: bool,
}

impl std::fmt::Debug for Guest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Guest").field("def", &self.def).field("suspended", &self.suspended).finish_non_exhaustive()
    }
}

/// What the runner refused, stopped or measured; one line each.
#[derive(Debug, Default, Clone)]
pub struct ScriptReceipt {
    pub lines: Vec<String>,
    /// Fuel spent by the last tick of each guest, in load order.
    pub last_tick_fuel: Vec<u64>,
}

#[derive(Debug)]
pub struct ScriptRunner {
    guests: Vec<Guest>,
    pending: Vec<(u32, String, Value)>,
    budget: u64,
    pub receipt: ScriptReceipt,
}

fn floats_of(v: Value) -> Vec<f32> {
    match v {
        Value::Bool(b) => vec![if b { 1.0 } else { 0.0 }],
        Value::Int(i) => vec![i as f32],
        Value::Float(f) => vec![f],
        Value::Time(t) => vec![t as f32],
        Value::Vec2(v) => v.to_array().to_vec(),
        Value::Vec3(v) => v.to_array().to_vec(),
        Value::Vec4(v) => v.to_array().to_vec(),
        Value::Rotation(q) => {
            let (axis, angle) = q.to_axis_angle();
            vec![axis.x, axis.y, axis.z, angle]
        }
    }
}

/// A Script field's value from the floats a guest sent, if the type and length fit.
fn value_of(ty: &str, f: &[f32]) -> Option<Value> {
    Some(match (ty, f.len()) {
        ("SFBool", 1) => Value::Bool(f[0] != 0.0),
        ("SFInt32", 1) => Value::Int(f[0] as i32),
        ("SFFloat", 1) => Value::Float(f[0]),
        ("SFTime", 1) => Value::Time(f64::from(f[0])),
        ("SFVec2f", 2) => Value::Vec2(glam::Vec2::new(f[0], f[1])),
        ("SFVec3f" | "SFColor", 3) => Value::Vec3(Vec3::new(f[0], f[1], f[2])),
        ("SFVec4f" | "SFColorRGBA", 4) => Value::Vec4(glam::Vec4::new(f[0], f[1], f[2], f[3])),
        _ => return None,
    })
}

/// A field's initial `value` attribute as floats (numbers and TRUE/FALSE).
fn initial(field: &ScriptField) -> Option<Vec<f32>> {
    let v: Vec<f32> = field
        .value
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .map(|t| match t {
            "true" | "TRUE" => Some(1.0),
            "false" | "FALSE" => Some(0.0),
            t => t.parse().ok(),
        })
        .collect::<Option<_>>()?;
    (!v.is_empty()).then_some(v)
}

impl ScriptRunner {
    /// Instantiate every Wasm Script of `scene`; `load(url)` returns the bytes
    /// of a url (the first that loads wins). Scripts that fail to load are in the receipt.
    pub fn new(scene: &Scene, budget: u64, load: impl FnMut(&str) -> Option<Vec<u8>>) -> Self {
        Self::with_metering(scene, budget, true, load)
    }

    /// As [`ScriptRunner::new`]; `metered = false` turns fuel off (no budget at all), to measure what metering costs.
    pub fn with_metering(
        scene: &Scene,
        budget: u64,
        metered: bool,
        mut load: impl FnMut(&str) -> Option<Vec<u8>>,
    ) -> Self {
        let mut config = Config::default();
        config.consume_fuel(metered);
        let engine = Engine::new(&config);
        let mut me =
            ScriptRunner { guests: Vec::new(), pending: Vec::new(), budget, receipt: ScriptReceipt::default() };
        for decl in scene.scripts.iter().filter(|d| !d.is_wgsl()) {
            match me.instantiate(&engine, decl, &mut load) {
                Ok(g) => me.guests.push(g),
                Err(e) => me.receipt.lines.push(format!("Script {}: not started: {e}", decl.def)),
            }
        }
        me.receipt.last_tick_fuel = vec![0; me.guests.len()];
        me
    }

    fn instantiate(
        &mut self,
        engine: &Engine,
        decl: &ScriptDecl,
        load: &mut impl FnMut(&str) -> Option<Vec<u8>>,
    ) -> Result<Guest, String> {
        let bytes = decl.url.iter().find_map(|u| load(u.trim())).ok_or("no url loaded")?;
        let module = Module::new(engine, &bytes[..]).map_err(|e| e.to_string())?;
        let mut store = Store::new(engine, Outbox::default());
        let _ = store.set_fuel(self.budget); // an error only when metering is off
        let mut linker = <Linker<Outbox>>::new(engine);
        linker
            .func_wrap("x3d", "emit", |mut caller: Caller<'_, Outbox>, field: i32, ptr: i32, len: i32| {
                let Some(Extern::Memory(mem)) = caller.get_export("memory") else { return };
                let n = len.clamp(0, 16) as usize;
                let mut raw = vec![0u8; 4 * n];
                if ptr < 0 || mem.read(&caller, ptr as usize, &mut raw).is_err() {
                    caller.data_mut().bad += 1;
                    return;
                }
                let vals = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                caller.data_mut().sent.push((field, vals));
            })
            .map_err(|e| e.to_string())?;
        let instance = linker.instantiate_and_start(&mut store, &module).map_err(|e| e.to_string())?;
        let memory = instance.get_memory(&store, "memory").ok_or("no exported memory")?;
        let f = |name: &str| format!("missing export {name}");
        let buffer_fn = instance.get_typed_func::<i32, i32>(&store, "x3d_buffer").map_err(|_| f("x3d_buffer"))?;
        let scratch_fn = instance.get_typed_func::<(), i32>(&store, "x3d_scratch").map_err(|_| f("x3d_scratch"))?;
        let init = instance.get_typed_func::<(i32, i64), ()>(&store, "x3d_init").map_err(|_| f("x3d_init"))?;
        let event = instance.get_typed_func::<(i32, i32), ()>(&store, "x3d_event").map_err(|_| f("x3d_event"))?;
        let tick = instance.get_typed_func::<f32, ()>(&store, "x3d_tick").map_err(|_| f("x3d_tick"))?;
        let buffer = buffer_fn.call(&mut store, 0).map_err(|e| e.to_string())? as u32;
        let scratch = scratch_fn.call(&mut store, ()).map_err(|e| e.to_string())? as u32;
        let n = decl.binds.first().map_or(0, |b| b.targets.len());
        init.call(&mut store, (n as i32, 1)).map_err(|e| e.to_string())?;
        let mut g = Guest {
            anim: decl.anim,
            def: decl.def.clone(),
            fields: decl.fields.clone(),
            binds: decl.binds.clone(),
            store,
            memory,
            buffer,
            scratch,
            event,
            tick,
            suspended: false,
        };
        // Initial field values arrive as events, in declaration order.
        for (i, field) in decl.fields.iter().enumerate() {
            if matches!(field.access.as_str(), "initializeOnly" | "inputOutput")
                && let Some(v) = initial(field)
            {
                deliver(self.budget, &mut self.receipt, &mut g, i as i32, &v);
            }
        }
        Ok(g)
    }

    /// The guest's `emit`s, checked: only to its own outputOnly/inputOutput fields, with the right length.
    fn collect(&mut self, gi: usize) -> Vec<(String, Value)> {
        let g = &mut self.guests[gi];
        let out = std::mem::take(g.store.data_mut());
        let mut ok = Vec::new();
        if out.bad > 0 {
            self.receipt.lines.push(format!("Script {}: {} emit(s) with a bad pointer refused", g.def, out.bad));
        }
        for (field, vals) in out.sent {
            let decl = usize::try_from(field).ok().and_then(|i| g.fields.get(i));
            match decl {
                Some(f) if matches!(f.access.as_str(), "outputOnly" | "inputOutput") => match value_of(&f.ty, &vals) {
                    Some(v) => ok.push((f.name.clone(), v)),
                    None => self.receipt.lines.push(format!(
                        "Script {}: emit to {} refused: {} values for {}",
                        g.def,
                        f.name,
                        vals.len(),
                        f.ty
                    )),
                },
                Some(f) => self
                    .receipt
                    .lines
                    .push(format!("Script {}: emit to {} refused: it is {}, not an output", g.def, f.name, f.access)),
                None => {
                    self.receipt.lines.push(format!("Script {}: emit to field #{field} refused: no such field", g.def));
                }
            }
        }
        ok
    }

    /// One frame: each guest ticks on its bound data (copied in, then the writable
    /// bindings copied back), then the event cascade runs with this runner as host.
    pub fn frame(&mut self, scene: &mut Scene, t: f64, dt: f32) -> Changes {
        let mut changes = Changes::default();
        for gi in 0..self.guests.len() {
            if self.guests[gi].suspended {
                continue;
            }
            // Copy in.
            let g = &mut self.guests[gi];
            let mut data: Vec<f32> = Vec::new();
            for b in &g.binds {
                for &t in &b.targets {
                    data.extend_from_slice(&read_field(scene, t, &b.field));
                }
            }
            let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            if g.memory.write(&mut g.store, g.buffer as usize, &raw).is_err() {
                self.receipt.lines.push(format!("Script {}: bound data does not fit its buffer; suspended", g.def));
                g.suspended = true;
                continue;
            }
            let _ = g.store.set_fuel(self.budget);
            let r = g.tick.call(&mut g.store, dt);
            let spent = self.guests[gi].store.get_fuel().map_or(0, |left| self.budget - left);
            self.receipt.last_tick_fuel[gi] = spent;
            if !check(self.budget, &mut self.receipt, &mut self.guests[gi], r, "tick") {
                continue;
            }
            // Copy out.
            let g = &mut self.guests[gi];
            let mut raw = vec![0u8; raw.len()];
            if g.memory.read(&g.store, g.buffer as usize, &mut raw).is_ok() {
                let back: Vec<f32> =
                    raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                let mut at = 0;
                for b in &g.binds {
                    for &t in &b.targets {
                        let n = width(&b.field);
                        if b.writable {
                            changes.merge(write_field(scene, t, &b.field, &back[at..at + n]));
                        }
                        at += n;
                    }
                }
            }
            let anim = self.guests[gi].anim;
            for (field, v) in self.collect(gi) {
                self.pending.push((anim, field, v));
            }
        }
        scene.finish_edits(&changes);
        changes.merge(scene.advance_with(t, Some(self)));
        changes
    }

    /// Guests still running.
    pub fn running(&self) -> usize {
        self.guests.iter().filter(|g| !g.suspended).count()
    }
}

/// Write `vals` to the guest's scratch and call `x3d_event`; returns false if the guest stopped.
fn deliver(budget: u64, receipt: &mut ScriptReceipt, g: &mut Guest, field: i32, vals: &[f32]) -> bool {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    if g.memory.write(&mut g.store, g.scratch as usize, &raw).is_err() {
        return false;
    }
    let _ = g.store.set_fuel(budget);
    let r = g.event.call(&mut g.store, (field, vals.len() as i32));
    check(budget, receipt, g, r, "event")
}

fn check(budget: u64, receipt: &mut ScriptReceipt, g: &mut Guest, r: Result<(), wasmi::Error>, what: &str) -> bool {
    match r {
        Ok(()) => true,
        Err(e) => {
            g.suspended = true;
            let why = if e.as_trap_code() == Some(wasmi::TrapCode::OutOfFuel) {
                format!("spent its budget of {budget} fuel")
            } else {
                format!("trapped ({e})")
            };
            receipt.lines.push(format!("Script {}: {what} {why}; suspended", g.def));
            false
        }
    }
}

impl ScriptHost for ScriptRunner {
    fn take_pending(&mut self) -> Vec<(u32, String, Value)> {
        std::mem::take(&mut self.pending)
    }

    fn event(&mut self, node: u32, field: &str, value: Value, _now: f64) -> Vec<(String, Value)> {
        let Some(gi) = self.guests.iter().position(|g| g.anim == node && !g.suspended) else {
            return Vec::new();
        };
        let name = crate::runtime::field_name(field);
        let Some(fi) = self.guests[gi]
            .fields
            .iter()
            .position(|f| f.name == name && matches!(f.access.as_str(), "inputOnly" | "inputOutput"))
        else {
            let def = self.guests[gi].def.clone();
            self.receipt.lines.push(format!("Script {def}: event to {name} dropped: not an input field"));
            return Vec::new();
        };
        if !deliver(self.budget, &mut self.receipt, &mut self.guests[gi], fi as i32, &floats_of(value)) {
            return Vec::new();
        }
        self.collect(gi)
    }
}

/// Floats per element of a bound field.
fn width(field: &str) -> usize {
    match field {
        "translation" | "scale" | "center" => 3,
        "rotation" | "scaleOrientation" => 4,
        _ => 0,
    }
}

fn read_field(scene: &Scene, anim: u32, field: &str) -> Vec<f32> {
    let Some(AnimNode::Target(Target::Transform { nodes, .. })) = scene.animation.nodes.get(anim as usize) else {
        return vec![0.0; width(field)];
    };
    let Some(Local::Trs(trs)) = nodes.first().map(|&n| &scene.nodes[n as usize].local) else {
        return vec![0.0; width(field)];
    };
    match field {
        "translation" => trs.translation.to_array().to_vec(),
        "scale" => trs.scale.to_array().to_vec(),
        "center" => trs.center.to_array().to_vec(),
        "rotation" | "scaleOrientation" => {
            let q = if field == "rotation" { trs.rotation } else { trs.scale_orientation };
            let (a, w) = q.to_axis_angle();
            vec![a.x, a.y, a.z, w]
        }
        _ => Vec::new(),
    }
}

fn write_field(scene: &mut Scene, anim: u32, field: &str, f: &[f32]) -> Changes {
    let v = match (field, f.len()) {
        (_, 3) => Value::Vec3(Vec3::new(f[0], f[1], f[2])),
        (_, 4) => Value::Rotation(glam::Quat::from_axis_angle(Vec3::new(f[0], f[1], f[2]).normalize_or_zero(), f[3])),
        _ => return Changes::default(),
    };
    scene.set_field(anim, field, v)
}
