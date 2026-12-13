//! Wasm Script guests (project extension). Feature `wasm-script`.
//!
//! A `Script` whose `url` is Wasm runs in its own interpreter instance
//! (wasmi) with its own linear memory. The guest never sees the host's
//! memory: bound data is **copied** into the guest before each tick and back
//! after it, and events cross as small copies through a scratch buffer.
//! Every call runs on a fuel budget; a guest that spends it is suspended and
//! the frame goes on. Anything refused or stopped is written to a receipt.
//!
//! Guest ABI (described in WIT in `docs/wit/x3d-script.wit`, in prose in `docs/WASM-SCRIPT-ABI.md`):
//! exports `memory`, `x3d_buffer(slot) -> ptr`, `x3d_scratch() -> ptr`,
//! `x3d_init(n: i32, seed: i64)`, `x3d_event(field: i32, len: i32)`,
//! `x3d_tick(dt: f32)`; imports `x3d.emit(field: i32, ptr: i32, len: i32)`.
//! Field numbers are the Script's `<field>`s in declaration order; values are
//! f32 lists (SFBool 0/1, SFTime truncated to f32).
//!
//! **v0** (no `x3d_abi` export): every binding is copied, in order, into the one buffer of slot 0.
//! **v1** (`x3d_abi() -> 1`): binding *i* has its own slot *i*. The guest also exports
//! `x3d_capacity(slot) -> floats` (a binding larger than that is refused at load) and
//! `x3d_bound(slot, count)` (called once per binding, before `x3d_init`). Only `rw` slots are copied back.
//!
//! The host can also **snapshot** every guest between frames and **restore** the snapshot into
//! fresh instances ([`ScriptRunner::snapshot`], [`ScriptRunner::restore`]), and **record a tape** of
//! every call into a guest and everything it sent back ([`ScriptRunner::start_tape`]), so another
//! engine (the JS host in `hosts/js`) can replay a run and be compared bit for bit.

use glam::Vec3;
use sha2::{Digest, Sha256};
use wasmi::{Caller, Config, Engine, Extern, Instance, Linker, Memory, Module, Store, TypedFunc, Val};

use crate::runtime::{AnimNode, Changes, Local, ScriptHost, Target, Value};
use crate::scene::{Scene, ScriptDecl, ScriptField};

/// Fuel one guest call may spend before it is stopped (wasmi counts roughly one unit per instruction).
pub const DEFAULT_BUDGET: u64 = 50_000_000;

/// First bytes of a snapshot ([`ScriptRunner::snapshot`]).
pub const SNAPSHOT_MAGIC: &[u8; 8] = b"X3DSNAP\x01";
/// First bytes of a tape ([`ScriptRunner::start_tape`]).
pub const TAPE_MAGIC: &[u8; 8] = b"X3DTAPE\x01";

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
    instance: Instance,
    memory: Memory,
    /// 0 or 1 (see the module docs).
    abi: u8,
    /// Per slot: (pointer, capacity in floats). v0: one slot holding every binding in order.
    buffers: Vec<(u32, u32)>,
    scratch: u32,
    event: TypedFunc<(i32, i32), ()>,
    tick: TypedFunc<f32, ()>,
    module_sha: [u8; 32],
    /// Emits taken out of the store after each call, until [`ScriptRunner::collect`] checks them.
    sent: Vec<(i32, Vec<f32>)>,
    bad: u32,
    suspended: bool,
}

impl std::fmt::Debug for Guest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Guest").field("def", &self.def).field("suspended", &self.suspended).finish_non_exhaustive()
    }
}

impl Guest {
    /// The floats each slot gets before a tick, and whether the slot is copied back.
    fn bound_in(&self, scene: &Scene) -> Vec<(Vec<f32>, bool)> {
        let per_bind = |b: &crate::scene::ScriptBind| -> Vec<f32> {
            b.targets.iter().flat_map(|&t| read_field(scene, t, &b.field)).collect()
        };
        if self.abi >= 1 {
            self.binds.iter().map(|b| (per_bind(b), b.writable)).collect()
        } else {
            vec![(self.binds.iter().flat_map(per_bind).collect(), self.binds.iter().any(|b| b.writable))]
        }
    }

    /// Move what the guest sent during the last call out of the store; returns it for the tape.
    fn drain(&mut self) -> (Vec<(i32, Vec<f32>)>, u32) {
        let out = std::mem::take(self.store.data_mut());
        self.sent.extend(out.sent.iter().cloned());
        self.bad += out.bad;
        (out.sent, out.bad)
    }

    /// Exported mutable globals, by name (the guest's state outside linear memory, if any).
    fn mutable_globals(&self) -> Vec<(String, u64)> {
        let mut v: Vec<(String, u64)> = self
            .instance
            .exports(&self.store)
            .filter_map(|e| {
                let name = e.name().to_owned();
                let g = e.into_global()?;
                g.ty(&self.store).mutability().is_mut().then(|| (name, bits_of(&g.get(&self.store))))
            })
            .collect();
        v.sort();
        v
    }
}

fn bits_of(v: &Val) -> u64 {
    match v {
        Val::I32(x) => u64::from(*x as u32),
        Val::I64(x) => *x as u64,
        Val::F32(x) => u64::from(x.to_bits()),
        Val::F64(x) => x.to_bits(),
        _ => 0,
    }
}

fn val_like(old: &Val, bits: u64) -> Val {
    match old {
        Val::I32(_) => Val::I32(bits as u32 as i32),
        Val::I64(_) => Val::I64(bits as i64),
        Val::F32(_) => Val::F32(f32::from_bits(bits as u32).into()),
        Val::F64(_) => Val::F64(f64::from_bits(bits).into()),
        v => v.clone(),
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
    tape: Option<Vec<u8>>,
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
        Value::Vec3d(v) => v.as_vec3().to_array().to_vec(),
        Value::Vec4(v) => v.to_array().to_vec(),
        Value::Rotation(q) => {
            let (axis, angle) = q.to_axis_angle();
            vec![axis.x, axis.y, axis.z, angle]
        }
        // The float ABI carries no text: a Wasm guest sees an SFString event with no values.
        Value::Str(_) | Value::List(_) => Vec::new(),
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
            t => crate::fields::float(t).ok(),
        })
        .collect::<Option<_>>()?;
    (!v.is_empty()).then_some(v)
}

// ---- little-endian writers and a reader, shared by snapshots and tapes ----

fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn put_str(b: &mut Vec<u8>, s: &str) {
    put_u32(b, s.len() as u32);
    b.extend_from_slice(s.as_bytes());
}
fn put_floats(b: &mut Vec<u8>, f: &[f32]) {
    put_u32(b, f.len() as u32);
    for v in f {
        b.extend_from_slice(&v.to_le_bytes());
    }
}
fn record(b: &mut Vec<u8>, tag: u8, gi: usize) {
    b.push(tag);
    b.extend_from_slice(&(gi as u16).to_le_bytes());
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let s = self.b.get(self.at..self.at + n).ok_or("snapshot truncated")?;
        self.at += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_| "u32")?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().map_err(|_| "u64")?))
    }
    fn str(&mut self) -> Result<String, String> {
        let n = self.u32()? as usize;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|e| e.to_string())
    }
}

/// One guest as a snapshot holds it.
#[derive(Debug, Clone)]
pub struct SnapshotGuest {
    pub def: String,
    pub module_sha256: [u8; 32],
    pub suspended: bool,
    pub abi: u8,
    pub globals: Vec<(String, u64)>,
    /// Where this guest's linear memory lies inside the snapshot bytes.
    pub memory: std::ops::Range<usize>,
}

/// Read a snapshot's guests (checks the magic and the checksum).
pub fn snapshot_guests(snap: &[u8]) -> Result<Vec<SnapshotGuest>, String> {
    if snap.len() < 8 + 4 + 32 || &snap[..8] != SNAPSHOT_MAGIC {
        return Err("not an x3d.wgpu Script snapshot".into());
    }
    let (body, sum) = snap.split_at(snap.len() - 32);
    if Sha256::digest(body).as_slice() != sum {
        return Err("snapshot damaged: its checksum does not match its contents".into());
    }
    let mut r = Reader { b: body, at: 8 };
    let n = r.u32()?;
    let mut out = Vec::new();
    for _ in 0..n {
        let def = r.str()?;
        let module_sha256: [u8; 32] = r.take(32)?.try_into().map_err(|_| "sha")?;
        let suspended = r.u8()? != 0;
        let abi = r.u8()?;
        let ng = r.u32()?;
        let mut globals = Vec::new();
        for _ in 0..ng {
            let name = r.str()?;
            globals.push((name, r.u64()?));
        }
        let len = r.u64()? as usize;
        let start = r.at;
        r.take(len)?;
        out.push(SnapshotGuest { def, module_sha256, suspended, abi, globals, memory: start..start + len });
    }
    if r.at != body.len() {
        return Err("snapshot has trailing bytes".into());
    }
    Ok(out)
}

/// Recompute a snapshot's checksum after editing it on purpose (tests and tools only:
/// a damaged snapshot is refused, an edited and resealed one is restored as it says).
pub fn reseal(snap: &mut [u8]) {
    if snap.len() >= 32 {
        let n = snap.len() - 32;
        let sum = Sha256::digest(&snap[..n]);
        snap[n..].copy_from_slice(&sum);
    }
}

impl ScriptRunner {
    /// Instantiate every Wasm Script of `scene`; `load(url)` returns the bytes
    /// of a url (the first that loads wins). Scripts that fail to load are in the receipt.
    pub fn new(scene: &Scene, budget: u64, load: impl FnMut(&str) -> Option<Vec<u8>>) -> Self {
        Self::with_options(scene, budget, true, false, load)
    }

    /// As [`ScriptRunner::new`]; `metered = false` turns fuel off (no budget at all), to measure what metering costs.
    pub fn with_metering(scene: &Scene, budget: u64, metered: bool, load: impl FnMut(&str) -> Option<Vec<u8>>) -> Self {
        Self::with_options(scene, budget, metered, false, load)
    }

    /// As [`ScriptRunner::new`], recording a tape from the first call (see [`ScriptRunner::start_tape`]).
    pub fn recording(scene: &Scene, budget: u64, load: impl FnMut(&str) -> Option<Vec<u8>>) -> Self {
        Self::with_options(scene, budget, true, true, load)
    }

    fn with_options(
        scene: &Scene,
        budget: u64,
        metered: bool,
        record: bool,
        mut load: impl FnMut(&str) -> Option<Vec<u8>>,
    ) -> Self {
        let mut config = Config::default();
        config.consume_fuel(metered);
        let engine = Engine::new(&config);
        let mut me = ScriptRunner {
            guests: Vec::new(),
            pending: Vec::new(),
            budget,
            tape: record.then(|| TAPE_MAGIC.to_vec()),
            receipt: ScriptReceipt::default(),
        };
        for decl in scene.scripts.iter().filter(|d| !d.is_wgsl()) {
            if let Err(e) = me.instantiate(&engine, decl, &mut load) {
                me.receipt.lines.push(format!("Script {}: not started: {e}", decl.def));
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
    ) -> Result<(), String> {
        let bytes = decl.url.iter().find_map(|u| load(u.trim())).ok_or("no url loaded")?;
        let module_sha: [u8; 32] = Sha256::digest(&bytes).into();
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
        let abi = match instance.get_typed_func::<(), i32>(&store, "x3d_abi") {
            Ok(a) => a.call(&mut store, ()).map_err(|e| e.to_string())?,
            Err(_) => 0,
        };
        if !(0..=1).contains(&abi) {
            return Err(format!("guest ABI {abi}; this host speaks 0 and 1"));
        }
        let buffer_fn = instance.get_typed_func::<i32, i32>(&store, "x3d_buffer").map_err(|_| f("x3d_buffer"))?;
        let scratch_fn = instance.get_typed_func::<(), i32>(&store, "x3d_scratch").map_err(|_| f("x3d_scratch"))?;
        let init = instance.get_typed_func::<(i32, i64), ()>(&store, "x3d_init").map_err(|_| f("x3d_init"))?;
        let event = instance.get_typed_func::<(i32, i32), ()>(&store, "x3d_event").map_err(|_| f("x3d_event"))?;
        let tick = instance.get_typed_func::<f32, ()>(&store, "x3d_tick").map_err(|_| f("x3d_tick"))?;
        let scratch = scratch_fn.call(&mut store, ()).map_err(|e| e.to_string())? as u32;
        let mut tape = Vec::new();
        let gi = self.guests.len();
        record(&mut tape, b'G', gi);
        tape.push(abi as u8);
        put_str(&mut tape, &decl.def);
        tape.extend_from_slice(&module_sha);
        let mut buffers = Vec::new();
        if abi >= 1 {
            let cap_fn = instance.get_typed_func::<i32, i32>(&store, "x3d_capacity").map_err(|_| f("x3d_capacity"))?;
            let bound_fn =
                instance.get_typed_func::<(i32, i32), ()>(&store, "x3d_bound").map_err(|_| f("x3d_bound"))?;
            for (slot, b) in decl.binds.iter().enumerate() {
                let ptr = buffer_fn.call(&mut store, slot as i32).map_err(|e| e.to_string())?;
                let cap = cap_fn.call(&mut store, slot as i32).map_err(|e| e.to_string())?;
                let need = b.targets.len() * width(&b.field);
                if ptr <= 0 || cap < 0 || need > cap as usize {
                    return Err(format!(
                        "bind #{slot} ({} of {} nodes) needs {need} floats; the guest holds {} in slot {slot}",
                        b.field,
                        b.targets.len(),
                        cap.max(0)
                    ));
                }
                buffers.push((ptr as u32, cap as u32));
            }
            for (slot, b) in decl.binds.iter().enumerate() {
                record(&mut tape, b'B', gi);
                put_u32(&mut tape, slot as u32);
                put_u32(&mut tape, b.targets.len() as u32);
                let _ = store.set_fuel(self.budget);
                bound_fn.call(&mut store, (slot as i32, b.targets.len() as i32)).map_err(|e| e.to_string())?;
            }
        } else {
            let ptr = buffer_fn.call(&mut store, 0).map_err(|e| e.to_string())?;
            buffers.push((ptr as u32, u32::MAX));
        }
        let n = decl.binds.first().map_or(0, |b| b.targets.len());
        record(&mut tape, b'N', gi);
        put_u32(&mut tape, n as u32);
        put_u64(&mut tape, 1);
        let _ = store.set_fuel(self.budget);
        init.call(&mut store, (n as i32, 1)).map_err(|e| e.to_string())?;
        let g = Guest {
            anim: decl.anim,
            def: decl.def.clone(),
            fields: decl.fields.clone(),
            binds: decl.binds.clone(),
            store,
            instance,
            memory,
            abi: abi as u8,
            buffers,
            scratch,
            event,
            tick,
            module_sha,
            sent: Vec::new(),
            bad: 0,
            suspended: false,
        };
        self.guests.push(g);
        let (sent, bad) = self.guests[gi].drain();
        outputs(&mut tape, gi, &sent, &[], bad);
        if let Some(t) = &mut self.tape {
            t.extend_from_slice(&tape);
        }
        // Initial field values arrive as events, in declaration order.
        for (i, field) in decl.fields.iter().enumerate() {
            if matches!(field.access.as_str(), "initializeOnly" | "inputOutput")
                && let Some(v) = initial(field)
            {
                self.deliver(gi, i as i32, &v);
            }
        }
        Ok(())
    }

    /// The guest's `emit`s since the last look, checked: only to its own outputOnly/inputOutput fields, with the right length.
    fn collect(&mut self, gi: usize) -> Vec<(String, Value)> {
        let g = &mut self.guests[gi];
        let sent = std::mem::take(&mut g.sent);
        let bad = std::mem::take(&mut g.bad);
        let mut ok = Vec::new();
        if bad > 0 {
            self.receipt.lines.push(format!("Script {}: {bad} emit(s) with a bad pointer refused", g.def));
        }
        for (field, vals) in sent {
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

    /// Write `vals` to the guest's scratch and call `x3d_event`; returns false if the guest stopped.
    fn deliver(&mut self, gi: usize, field: i32, vals: &[f32]) -> bool {
        let budget = self.budget;
        if let Some(t) = &mut self.tape {
            record(t, b'E', gi);
            t.extend_from_slice(&field.to_le_bytes());
            put_floats(t, vals);
        }
        let g = &mut self.guests[gi];
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        if g.memory.write(&mut g.store, g.scratch as usize, &raw).is_err() {
            return false;
        }
        let _ = g.store.set_fuel(budget);
        let r = g.event.call(&mut g.store, (field, vals.len() as i32));
        let ok = check(budget, &mut self.receipt, g, r, "event");
        let (sent, bad) = self.guests[gi].drain();
        if let Some(t) = &mut self.tape {
            outputs(t, gi, &sent, &[], bad);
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
            let g = &mut self.guests[gi];
            let slots = g.bound_in(scene);
            // Copy in.
            let mut fits = true;
            for (&(ptr, _), (data, _)) in g.buffers.iter().zip(&slots) {
                let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                fits &= g.memory.write(&mut g.store, ptr as usize, &raw).is_ok();
            }
            if !fits {
                self.receipt.lines.push(format!("Script {}: bound data does not fit its buffer; suspended", g.def));
                g.suspended = true;
                continue;
            }
            if let Some(tp) = &mut self.tape {
                record(tp, b'T', gi);
                tp.extend_from_slice(&dt.to_le_bytes());
                put_u32(tp, slots.len() as u32);
                for (data, w) in &slots {
                    tp.push(u8::from(*w));
                    put_floats(tp, data);
                }
            }
            let _ = g.store.set_fuel(self.budget);
            let r = g.tick.call(&mut g.store, dt);
            let spent = g.store.get_fuel().map_or(0, |left| self.budget - left);
            self.receipt.last_tick_fuel[gi] = spent;
            let ok = check(self.budget, &mut self.receipt, &mut self.guests[gi], r, "tick");
            // Copy out, only the writable slots.
            let g = &mut self.guests[gi];
            let mut back: Vec<(u32, Vec<f32>)> = Vec::new();
            if ok {
                for (slot, (&(ptr, _), (data, w))) in g.buffers.iter().zip(&slots).enumerate() {
                    if !w {
                        continue;
                    }
                    let mut raw = vec![0u8; 4 * data.len()];
                    if g.memory.read(&g.store, ptr as usize, &mut raw).is_ok() {
                        back.push((
                            slot as u32,
                            raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
                        ));
                    }
                }
                for (slot, vals) in &back {
                    let binds: Vec<&crate::scene::ScriptBind> =
                        if g.abi >= 1 { vec![&g.binds[*slot as usize]] } else { g.binds.iter().collect() };
                    let mut at = 0;
                    for b in binds {
                        for &t in &b.targets {
                            let n = width(&b.field);
                            if b.writable {
                                changes.merge(write_field(scene, t, &b.field, &vals[at..at + n]));
                            }
                            at += n;
                        }
                    }
                }
            }
            let (sent, bad) = self.guests[gi].drain();
            if let Some(tp) = &mut self.tape {
                outputs(tp, gi, &sent, &back, bad);
            }
            if !ok {
                continue;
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

    /// Guest `gi`'s ABI version and its slots as (pointer, capacity in floats).
    pub fn slots(&self, gi: usize) -> Option<(u8, Vec<(u32, u32)>)> {
        self.guests.get(gi).map(|g| (g.abi, g.buffers.clone()))
    }

    /// Guest `gi`'s event scratch buffer (16 floats).
    pub fn scratch(&self, gi: usize) -> Option<u32> {
        self.guests.get(gi).map(|g| g.scratch)
    }

    /// Start (or restart) recording a tape: every call into a guest from now on, with what it
    /// was given (event values, bound data in) and what it gave back (emits, bound data out).
    /// The format is in `docs/WASM-SCRIPT-ABI.md`.
    pub fn start_tape(&mut self) {
        let mut t = TAPE_MAGIC.to_vec();
        for (gi, g) in self.guests.iter().enumerate() {
            record(&mut t, b'G', gi);
            t.push(g.abi);
            put_str(&mut t, &g.def);
            t.extend_from_slice(&g.module_sha);
        }
        self.tape = Some(t);
    }

    /// The tape so far (recording stops).
    pub fn take_tape(&mut self) -> Option<Vec<u8>> {
        self.tape.take()
    }

    /// Every guest's state between frames: its linear memory, its exported mutable globals,
    /// whether it is suspended, and the sha256 of its module; then a sha256 of all of it.
    ///
    /// What it rests on: between calls a guest's state is its linear memory and globals. A
    /// Rust or C guest's stack pointer is a global that is not exported, but every call
    /// returns it to where it started, so between calls it holds its initial value.
    pub fn snapshot(&self) -> Vec<u8> {
        let mut b = SNAPSHOT_MAGIC.to_vec();
        put_u32(&mut b, self.guests.len() as u32);
        for g in &self.guests {
            put_str(&mut b, &g.def);
            b.extend_from_slice(&g.module_sha);
            b.push(u8::from(g.suspended));
            b.push(g.abi);
            let globals = g.mutable_globals();
            put_u32(&mut b, globals.len() as u32);
            for (name, bits) in globals {
                put_str(&mut b, &name);
                put_u64(&mut b, bits);
            }
            let data = g.memory.data(&g.store);
            put_u64(&mut b, data.len() as u64);
            b.extend_from_slice(data);
        }
        let sum = Sha256::digest(&b);
        b.extend_from_slice(&sum);
        b
    }

    /// Put every guest back as `snap` holds it. Nothing changes unless all of it checks:
    /// the checksum, the guests (same DEFs, same order), and each guest's module (same sha256).
    pub fn restore(&mut self, snap: &[u8]) -> Result<(), String> {
        let gs = snapshot_guests(snap)?;
        if gs.len() != self.guests.len() {
            return Err(format!("snapshot holds {} guests, this scene runs {}", gs.len(), self.guests.len()));
        }
        for (s, g) in gs.iter().zip(&self.guests) {
            if s.def != g.def {
                return Err(format!("snapshot guest {} where this scene has {}", s.def, g.def));
            }
            if s.module_sha256 != g.module_sha {
                return Err(format!("Script {}: the snapshot is of a different module (sha256 differs)", g.def));
            }
            if g.memory.data(&g.store).len() > s.memory.len() {
                return Err(format!("Script {}: memory is larger than the snapshot's", g.def));
            }
            let names: Vec<String> = g.mutable_globals().into_iter().map(|(n, _)| n).collect();
            if names != s.globals.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>() {
                return Err(format!("Script {}: exported globals differ from the snapshot's", g.def));
            }
        }
        for (s, g) in gs.iter().zip(&mut self.guests) {
            let have = g.memory.data(&g.store).len();
            let want = s.memory.len();
            if want > have {
                let pages = ((want - have) / 65_536) as u64;
                g.memory.grow(&mut g.store, pages).map_err(|e| format!("Script {}: {e}", g.def))?;
            }
            g.memory.data_mut(&mut g.store).copy_from_slice(&snap[s.memory.clone()]);
            for (name, bits) in &s.globals {
                if let Some(gl) = g.instance.get_global(&g.store, name) {
                    let v = val_like(&gl.get(&g.store), *bits);
                    gl.set(&mut g.store, v).map_err(|e| e.to_string())?;
                }
            }
            g.suspended = s.suspended;
            *g.store.data_mut() = Outbox::default();
            g.sent.clear();
            g.bad = 0;
        }
        self.pending.clear();
        Ok(())
    }
}

/// Tape record 'O': what one call gave back.
fn outputs(t: &mut Vec<u8>, gi: usize, sent: &[(i32, Vec<f32>)], back: &[(u32, Vec<f32>)], bad: u32) {
    record(t, b'O', gi);
    put_u32(t, sent.len() as u32);
    for (field, vals) in sent {
        t.extend_from_slice(&field.to_le_bytes());
        put_floats(t, vals);
    }
    put_u32(t, back.len() as u32);
    for (slot, vals) in back {
        put_u32(t, *slot);
        put_floats(t, vals);
    }
    put_u32(t, bad);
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
        if !self.deliver(gi, fi as i32, &floats_of(value)) {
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
