//! ECMAScript Scripts. Feature `ecmascript`.
//!
//! 🎨 **What runs.** Most X3D files in the wild script in JavaScript: a `<Script>` with `<field>`s and
//! code in its CDATA (or an `ecmascript:` url, or a `.js` file). Each Script gets its own JavaScript
//! context (Boa, a JS engine in pure Rust, so the browser build runs it too) holding:
//! - the X3D field types of the ECMAScript binding (`SFVec3f`, `SFRotation`, `SFColor`, … with their
//!   methods, MF arrays, `Browser.print`), from `ecmascript_prelude.js`;
//! - one global per field, holding its value;
//! - the Script's code.
//!
//! An event into field `f` calls the function `f(value, timestamp)` (for an inputOutput field, `set_f`).
//! Once every event of the timestamp has reached the Script, `eventsProcessed()` runs, once. Every output field the code assigned (or changed in place, `pos.x = 1`) sends
//! its value as an event, in the same cascade. `initialize()` runs at load; what it sends leaves in the
//! first frame.
//!
//! MF fields go out as events too (an MFVec3f to a Coordinate's `point`, an MFString to a Text). An
//! SFNode / MFNode field holds the nodes inside it as objects: `shape.appearance.material.diffuseColor`
//! reads the Material as it is now, and assigning to it (or changing it in place) sends the event straight
//! there, in the same cascade, as `directOutput` does. Readable: Transform, Material, lights, Switch,
//! TextureTransform, Coordinate, Text and TimeSensor fields (see [`crate::access`]).
//!
//! `Browser.createX3DFromString`, `addChildren` / `removeChildren` / `children` on a Transform it holds and
//! `Browser.currentScene.addRootNode` / `removeRootNode` change the scene graph (see [`crate::browser`]);
//! `Browser.currentTime` is the timestamp of the event being handled.
//!
//! Not yet: `createX3DFromURL`, `createNode`, `prepareEvents`, `shutdown`.
//!
//! 🦀 A runaway loop is stopped by Boa's loop-iteration limit, and its error is logged like any other.

use boa_engine::object::builtins::JsArray;
use boa_engine::{Context, JsString, JsValue, Source};
use glam::{Quat, Vec2, Vec3, Vec4};

use crate::access::{Field, fields_of};
use crate::runtime::{AnimNode, EventCtx, LOAD_TIME, List, Pool, ScriptHost, Value, field_name};
use crate::scene::{NodeRef, Scene, ScriptField};

/// The X3D types and the field plumbing, loaded before each Script's code.
pub const PRELUDE: &str = include_str!("ecmascript_prelude.js");

/// Loop iterations one call may run before Boa stops it.
pub const LOOP_LIMIT: u64 = 10_000_000;

/// Lines kept in [`JsHost::log`].
const LOG_LINES: usize = 1000;

/// What a Script sent, before strings get their place in the scene's table.
#[derive(Debug, Clone, PartialEq)]
enum Out {
    Value(Value),
    Text(String),
    List(List),
}

struct Guest {
    anim: u32,
    def: String,
    fields: Vec<ScriptField>,
    ctx: Context,
    /// Its code didn't load: it takes no events.
    broken: bool,
    /// The event-graph nodes its SFNode / MFNode fields reach (their fields are read before each call).
    refs: Vec<u32>,
}

impl std::fmt::Debug for Guest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Guest").field("def", &self.def).field("broken", &self.broken).finish_non_exhaustive()
    }
}

/// Runs a scene's ECMAScript Scripts: a [`ScriptHost`] for [`Scene::advance_with`].
#[derive(Debug)]
pub struct JsHost {
    guests: Vec<Guest>,
    /// Events Scripts sent outside a cascade (from `initialize`): (node, field, value).
    pending: Vec<(u32, String, Out)>,
    /// Writes to other nodes outside a cascade (from `initialize`): (node, field, value).
    pending_direct: Vec<(u32, String, Out)>,
    /// What Scripts printed, and their errors, one line each, oldest first (the last [`LOG_LINES`]).
    pub log: Vec<String>,
    /// Scenes created and children added or removed outside a cascade (from `initialize`).
    pending_created: Vec<String>,
    pending_structure: Vec<crate::browser::StructEdit>,
}

impl JsHost {
    /// Load every ECMAScript Script of `scene` and run its `initialize()`. `load` reads a `.js` url
    /// (relative to the scene) when the code is not inline; `|_| None` for none.
    pub fn new(scene: &Scene, mut load: impl FnMut(&str) -> Option<Vec<u8>>) -> Self {
        let mut host = Self {
            guests: Vec::new(),
            pending: Vec::new(),
            pending_direct: Vec::new(),
            log: Vec::new(),
            pending_created: Vec::new(),
            pending_structure: Vec::new(),
        };
        for decl in scene.scripts.iter().filter(|d| d.is_ecmascript()) {
            let code = decl.source.clone().or_else(|| {
                let url = decl.js_url()?;
                String::from_utf8(load(url)?).ok()
            });
            let mut ctx = Context::default();
            ctx.runtime_limits_mut().set_loop_iteration_limit(LOOP_LIMIT);
            let mut guest = Guest {
                anim: decl.anim,
                def: decl.def.clone(),
                fields: decl.fields.clone(),
                ctx,
                broken: false,
                refs: Vec::new(),
            };
            let nodes = &scene.animation.nodes;
            let node_fields: Vec<(String, String)> = decl
                .nodes
                .iter()
                .map(|(name, refs)| {
                    let mut json = String::from("[");
                    for (i, r) in refs.iter().enumerate() {
                        if i > 0 {
                            json.push(',');
                        }
                        describe(r, nodes, &mut guest.refs, &mut json);
                    }
                    json.push(']');
                    (name.clone(), json)
                })
                .collect();
            let Some(code) = code else {
                host.note(&guest.def, "no code (its .js url did not load)");
                guest.broken = true;
                host.guests.push(guest);
                continue;
            };
            let loaded = guest.ctx.eval(Source::from_bytes(PRELUDE)).and_then(|_| {
                for f in &decl.fields {
                    let args = [f.name.as_str(), f.ty.as_str(), f.access.as_str(), f.value.as_str()]
                        .map(|s| JsValue::from(JsString::from(s)));
                    call(&mut guest.ctx, "__x3d_field", &args)?;
                }
                for (name, json) in &node_fields {
                    let args = [name.as_str(), json.as_str()].map(|s| JsValue::from(JsString::from(s)));
                    call(&mut guest.ctx, "__x3d_node_field", &args)?;
                }
                guest.ctx.eval(Source::from_bytes(code.as_bytes()))
            });
            if let Err(e) = loaded {
                host.note(&guest.def, &format!("did not load: {e}"));
                guest.broken = true;
                host.guests.push(guest);
                continue;
            }
            snapshot(&mut guest, scene, nodes, &Pool::default());
            created_base(&mut guest, scene.created.len() + host.pending_created.len());
            let sent =
                call(&mut guest.ctx, "__x3d_lifecycle", &[JsString::from("initialize").into(), LOAD_TIME.into()]);
            host.drain_prints(&mut guest);
            let (created, structure) = structure_taken(&mut guest);
            host.pending_created.extend(created);
            host.pending_structure.extend(structure);
            host.pending_direct.extend(direct_writes(&mut guest));
            match sent {
                Ok(v) => {
                    for (field, out) in outputs(&mut guest, &v) {
                        host.pending.push((guest.anim, field, out));
                    }
                }
                Err(e) => host.note(&guest.def, &format!("initialize: {e}")),
            }
            host.guests.push(guest);
        }
        host
    }

    /// How many Scripts loaded and run.
    pub fn running(&self) -> usize {
        self.guests.iter().filter(|g| !g.broken).count()
    }

    fn note(&mut self, def: &str, line: &str) {
        let line = format!("Script {def}: {line}");
        log::warn!("{line}");
        self.push_log(line);
    }

    fn push_log(&mut self, line: String) {
        if self.log.len() >= LOG_LINES {
            self.log.remove(0);
        }
        self.log.push(line);
    }

    /// Move what the script printed into the log.
    fn drain_prints(&mut self, g: &mut Guest) {
        let Ok(v) = g.ctx.eval(Source::from_bytes("__x3d_printed.splice(0)")) else { return };
        for item in array(&mut g.ctx, &v) {
            let text = item.to_string(&mut g.ctx).map(|s| s.to_std_string_escaped()).unwrap_or_default();
            log::info!("{}: {text}", g.def);
            self.push_log(format!("{}: {text}", g.def));
        }
    }
}

/// `s` as a JSON string.
fn json_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn json_num(x: f64, out: &mut String) {
    if x.is_finite() {
        out.push_str(&x.to_string());
    } else {
        out.push('0');
    }
}

fn json_nums(xs: &[f32], out: &mut String) {
    out.push('[');
    for (i, &x) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_num(f64::from(x), out);
    }
    out.push(']');
}

/// An event value in the flat form `__x3d_wrap` takes, as JSON.
fn json_value(v: Value, pool: &Pool, out: &mut String) {
    match v {
        Value::Bool(b) => out.push_str(if b { "true" } else { "false" }),
        Value::Int(i) => out.push_str(&i.to_string()),
        Value::Float(f) => json_num(f64::from(f), out),
        Value::Time(t) => json_num(t, out),
        Value::Vec2(v) => json_nums(&v.to_array(), out),
        Value::Vec3(v) => json_nums(&v.to_array(), out),
        Value::Vec3d(v) => {
            out.push('[');
            for (i, x) in v.to_array().into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                json_num(x, out);
            }
            out.push(']');
        }
        Value::Vec4(v) => json_nums(&v.to_array(), out),
        Value::Rotation(q) => json_nums(&axis_angle(q), out),
        Value::Str(_) => json_str(pool.text(v).unwrap_or(""), out),
        Value::List(_) => match pool.get(v) {
            Some(l) => json_list(l, out),
            None => out.push_str("[]"),
        },
    }
}

fn json_list(l: &List, out: &mut String) {
    let mut items = |n: usize, f: &mut dyn FnMut(usize, &mut String)| {
        out.push('[');
        for i in 0..n {
            if i > 0 {
                out.push(',');
            }
            f(i, out);
        }
        out.push(']');
    };
    match l {
        List::Bool(v) => items(v.len(), &mut |i, o| o.push_str(if v[i] { "true" } else { "false" })),
        List::Int(v) => items(v.len(), &mut |i, o| o.push_str(&v[i].to_string())),
        List::Float(v) => items(v.len(), &mut |i, o| json_num(f64::from(v[i]), o)),
        List::Time(v) => items(v.len(), &mut |i, o| json_num(v[i], o)),
        List::Vec2(v) => items(v.len(), &mut |i, o| json_nums(&v[i].to_array(), o)),
        List::Vec3(v) => items(v.len(), &mut |i, o| json_nums(&v[i].to_array(), o)),
        List::Vec4(v) => items(v.len(), &mut |i, o| json_nums(&v[i].to_array(), o)),
        List::Rotation(v) => items(v.len(), &mut |i, o| json_nums(&axis_angle(v[i]), o)),
        List::Str(v) => items(v.len(), &mut |i, o| json_str(&v[i], o)),
    }
}

fn axis_angle(q: Quat) -> [f32; 4] {
    let (axis, angle) = q.to_axis_angle();
    [axis.x, axis.y, axis.z, angle]
}

/// The descriptor `__x3d_make_node` builds a node object from; collects the event-graph nodes it reaches.
fn describe(r: &NodeRef, nodes: &[AnimNode], refs: &mut Vec<u32>, out: &mut String) {
    out.push_str("{\"id\":");
    out.push_str(&r.anim.map_or(-1, i64::from).to_string());
    out.push_str(",\"def\":");
    json_str(&r.def, out);
    out.push_str(",\"type\":");
    json_str(&r.type_name, out);
    out.push_str(",\"fields\":{");
    if let Some(a) = r.anim {
        if !refs.contains(&a) {
            refs.push(a);
        }
        for (i, (name, ty)) in fields_of(nodes, a).iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            json_str(name, out);
            out.push(':');
            json_str(ty, out);
        }
    }
    out.push_str("},\"kids\":{");
    for (i, (field, mf, kids)) in r.kids.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_str(field, out);
        out.push_str(if *mf { ":[true,[" } else { ":[false,[" });
        for (j, k) in kids.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            describe(k, nodes, refs, out);
        }
        out.push_str("]]");
    }
    out.push_str("}}");
}

/// Tell the script what the nodes it holds look like now.
fn snapshot(g: &mut Guest, scene: &Scene, nodes: &[AnimNode], pool: &Pool) {
    if g.refs.is_empty() {
        return;
    }
    let mut json = String::from("{");
    for (i, &id) in g.refs.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!("\"{id}\":{{"));
        let mut first = true;
        for (name, _) in fields_of(nodes, id) {
            let Some(f) = scene.read_field(nodes, id, name) else { continue };
            if !std::mem::take(&mut first) {
                json.push(',');
            }
            json_str(name, &mut json);
            json.push(':');
            match f {
                Field::Value(v) => json_value(v, pool, &mut json),
                Field::Text(s) => json_str(&s, &mut json),
                Field::List(l) => json_list(&l, &mut json),
            }
        }
        json.push('}');
    }
    json.push('}');
    let _ = call(&mut g.ctx, "__x3d_snapshot", &[JsString::from(json.as_str()).into()]);
}

/// What the script wrote to other nodes this call: (node, field, value).
fn direct_writes(g: &mut Guest) -> Vec<(u32, String, Out)> {
    if g.refs.is_empty() {
        return Vec::new();
    }
    let Ok(v) = call(&mut g.ctx, "__x3d_direct_take", &[]) else { return Vec::new() };
    let items = array(&mut g.ctx, &v);
    let mut out = Vec::new();
    for w in items.chunks(4) {
        let [id, field, ty, value] = w else { continue };
        let (Some(id), Some(field), Some(ty)) = (id.as_number(), field.as_string(), ty.as_string()) else { continue };
        let id = id as u32;
        if !g.refs.contains(&id) {
            continue;
        }
        let ty = ty.to_std_string_escaped();
        if let Some(o) = from_js(&ty, value, &mut g.ctx) {
            out.push((id, field.to_std_string_escaped(), o));
        }
    }
    out
}

/// Tell the script where the scenes it creates next will go in [`Scene::created`].
fn created_base(g: &mut Guest, base: usize) {
    let _ = g.ctx.eval(Source::from_bytes(format!("__x3d_created_base = {base};").as_bytes()));
}

/// The scenes the script created this call (X3D texts) and the children it added or removed.
fn structure_taken(g: &mut Guest) -> (Vec<String>, Vec<crate::browser::StructEdit>) {
    use crate::browser::{Op, StructEdit};
    let Ok(v) = call(&mut g.ctx, "__x3d_struct_take", &[]) else { return (Vec::new(), Vec::new()) };
    let both = array(&mut g.ctx, &v);
    let [texts, edits] = &both[..] else { return (Vec::new(), Vec::new()) };
    let texts =
        array(&mut g.ctx, texts).iter().filter_map(|t| t.as_string().map(|s| s.to_std_string_escaped())).collect();
    let mut out = Vec::new();
    for e in array(&mut g.ctx, edits) {
        let parts = array(&mut g.ctx, &e);
        let [parent, op, created] = &parts[..] else { continue };
        let parent = parent.as_number().filter(|&p| p >= 0.0).map(|p| p as u32);
        if parent.is_some_and(|p| !g.refs.contains(&p)) {
            continue;
        }
        let op = match op.as_number() {
            Some(0.0) => Op::Remove,
            Some(2.0) => Op::Replace,
            _ => Op::Add,
        };
        let created =
            array(&mut g.ctx, created).iter().filter_map(boa_engine::JsValue::as_number).map(|k| k as u32).collect();
        out.push(StructEdit { parent, op, created });
    }
    (texts, out)
}

/// Call global function `name`.
fn call(ctx: &mut Context, name: &str, args: &[JsValue]) -> boa_engine::JsResult<JsValue> {
    let f = ctx.global_object().get(JsString::from(name), ctx)?;
    let Some(f) = f.as_callable() else {
        return Err(boa_engine::JsNativeError::typ().with_message(format!("{name} is not a function")).into());
    };
    f.call(&JsValue::undefined(), args, ctx)
}

/// The items of a JS array (none if `v` is not one).
fn array(ctx: &mut Context, v: &JsValue) -> Vec<JsValue> {
    let Some(obj) = v.as_object() else { return Vec::new() };
    let Ok(arr) = JsArray::from_object(obj.clone()) else { return Vec::new() };
    let n = arr.length(ctx).unwrap_or(0);
    (0..n).filter_map(|i| arr.get(i, ctx).ok()).collect()
}

/// `__x3d_collect`'s answer, `[name, flat value, …]`, as events (field names in normal form).
fn outputs(g: &mut Guest, v: &JsValue) -> Vec<(String, Out)> {
    let items = array(&mut g.ctx, v);
    let mut out = Vec::new();
    for pair in items.chunks(2) {
        let [name, value] = pair else { continue };
        let Some(name) = name.as_string().map(|s| s.to_std_string_escaped()) else { continue };
        let Some(field) = g.fields.iter().find(|f| f.name == name) else { continue };
        if let Some(o) = from_js(&field.ty, value, &mut g.ctx) {
            out.push((field_name(&name).to_owned(), o));
        }
    }
    out
}

/// A flat JS value (number, boolean, string or list of numbers) as an event of X3D type `ty`.
fn from_js(ty: &str, v: &JsValue, ctx: &mut Context) -> Option<Out> {
    // SFNode / MFNode: the DEF names of the nodes (see `__x3d_flat`), as a string list.
    if ty == "SFNode" || ty == "MFNode" {
        let names = array(ctx, v).iter().filter_map(|x| x.as_string().map(|s| s.to_std_string_escaped())).collect();
        return Some(Out::List(List::Str(names)));
    }
    if let Some(one) = ty.strip_prefix("MF") {
        return mf_from_js(one, v, ctx).map(Out::List);
    }
    let wide: Vec<f64> = array(ctx, v).iter().map(|x| x.as_number().unwrap_or(0.0)).collect();
    let d = |i: usize| wide.get(i).copied().unwrap_or(0.0);
    let n = |i: usize| d(i) as f32;
    let num = || v.as_number().or_else(|| v.as_boolean().map(|b| f64::from(u8::from(b))));
    Some(Out::Value(match ty {
        "SFBool" => Value::Bool(v.as_boolean().or_else(|| num().map(|x| x != 0.0))?),
        "SFInt32" => Value::Int(num()? as i32),
        "SFFloat" | "SFDouble" => Value::Float(num()? as f32),
        "SFTime" => Value::Time(num()?),
        "SFString" => return Some(Out::Text(v.as_string()?.to_std_string_escaped())),
        "SFVec2f" | "SFVec2d" => Value::Vec2(Vec2::new(n(0), n(1))),
        "SFVec3d" => Value::Vec3d(glam::DVec3::new(d(0), d(1), d(2))),
        "SFVec3f" | "SFColor" => Value::Vec3(Vec3::new(n(0), n(1), n(2))),
        "SFVec4f" | "SFVec4d" | "SFColorRGBA" => Value::Vec4(Vec4::new(n(0), n(1), n(2), n(3))),
        "SFRotation" => {
            let axis = Vec3::new(n(0), n(1), n(2));
            Value::Rotation(if axis.length_squared() > 0.0 {
                Quat::from_axis_angle(axis.normalize(), n(3))
            } else {
                Quat::IDENTITY
            })
        }
        _ => return None,
    }))
}

/// A flat JS list as an MF value whose items have type `SF{one}`.
fn mf_from_js(one: &str, v: &JsValue, ctx: &mut Context) -> Option<List> {
    let ty = format!("SF{one}");
    let items: Vec<Out> = array(ctx, v).iter().filter_map(|x| from_js(&ty, x, ctx)).collect();
    macro_rules! pick {
        ($variant:ident, $pat:pat => $x:expr) => {
            List::$variant(
                items
                    .into_iter()
                    .filter_map(|o| match o {
                        $pat => Some($x),
                        _ => None,
                    })
                    .collect(),
            )
        };
    }
    Some(match one {
        "Bool" => pick!(Bool, Out::Value(Value::Bool(b)) => b),
        "Int32" => pick!(Int, Out::Value(Value::Int(i)) => i),
        "Float" | "Double" => pick!(Float, Out::Value(Value::Float(f)) => f),
        "Time" => pick!(Time, Out::Value(Value::Time(t)) => t),
        "Vec2f" | "Vec2d" => pick!(Vec2, Out::Value(Value::Vec2(x)) => x),
        "Vec3f" | "Vec3d" | "Color" => pick!(Vec3, Out::Value(Value::Vec3(x)) => x),
        "Vec4f" | "Vec4d" | "ColorRGBA" => pick!(Vec4, Out::Value(Value::Vec4(x)) => x),
        "Rotation" => pick!(Rotation, Out::Value(Value::Rotation(q)) => q),
        "String" => pick!(Str, Out::Text(s) => s),
        _ => return None,
    })
}

/// An event value as the flat JS value `__x3d_wrap` turns into a field of type `ty`.
fn to_js(v: Value, pool: &Pool, ctx: &mut Context) -> JsValue {
    let list = |xs: &[f32], ctx: &mut Context| -> JsValue {
        JsArray::from_iter(xs.iter().map(|&x| JsValue::from(f64::from(x))), ctx).into()
    };
    match v {
        Value::Bool(b) => b.into(),
        Value::Int(i) => i.into(),
        Value::Float(f) => f64::from(f).into(),
        Value::Time(t) => t.into(),
        Value::Vec2(v) => list(&v.to_array(), ctx),
        Value::Vec3(v) => list(&v.to_array(), ctx),
        Value::Vec3d(v) => JsArray::from_iter(v.to_array().map(JsValue::from), ctx).into(),
        Value::Vec4(v) => list(&v.to_array(), ctx),
        Value::Rotation(q) => list(&axis_angle(q), ctx),
        Value::Str(_) => JsString::from(pool.text(v).unwrap_or("")).into(),
        // An MF value goes over as JSON (one parse, rather than an array built item by item).
        Value::List(_) => {
            let mut json = String::new();
            match pool.get(v) {
                Some(l) => json_list(l, &mut json),
                None => json.push_str("[]"),
            }
            call(ctx, "__x3d_json", &[JsString::from(json.as_str()).into()]).unwrap_or_default()
        }
    }
}

fn resolve(out: Out, pool: &mut Pool) -> Value {
    match out {
        Out::Value(v) => v,
        Out::Text(s) => pool.string(&s),
        Out::List(l) => pool.list(l),
    }
}

impl ScriptHost for JsHost {
    fn take_pending(&mut self) -> Vec<(u32, String, Value)> {
        let mut pool = Pool::default();
        std::mem::take(&mut self.pending).into_iter().map(|(n, f, o)| (n, f, resolve(o, &mut pool))).collect()
    }

    fn event(&mut self, node: u32, field: &str, value: Value, now: f64) -> Vec<(String, Value)> {
        let scene = Scene::default();
        let mut pool = Pool::default();
        let mut ctx = EventCtx::new(&mut pool, &scene, &[], 0);
        self.event_with(node, field, value, now, &mut ctx)
    }

    fn take_pending_with(&mut self, ctx: &mut EventCtx<'_>) -> Vec<(u32, String, Value)> {
        ctx.created.append(&mut self.pending_created);
        ctx.structure.append(&mut self.pending_structure);
        for (n, f, o) in std::mem::take(&mut self.pending_direct) {
            let v = resolve(o, ctx.pool);
            ctx.direct.push((n, f, v));
        }
        std::mem::take(&mut self.pending).into_iter().map(|(n, f, o)| (n, f, resolve(o, ctx.pool))).collect()
    }

    fn event_with(
        &mut self,
        node: u32,
        field: &str,
        value: Value,
        now: f64,
        ctx: &mut EventCtx<'_>,
    ) -> Vec<(String, Value)> {
        let Some(gi) = self.guests.iter().position(|g| g.anim == node && !g.broken) else { return Vec::new() };
        let mut g = self.guests.swap_remove(gi);
        let wanted = field_name(field);
        let name = g
            .fields
            .iter()
            .find(|f| field_name(&f.name) == wanted && matches!(f.access.as_str(), "inputOnly" | "inputOutput"))
            .map(|f| f.name.clone());
        let mut events = Vec::new();
        match name {
            None => self.note(&g.def, &format!("event to {wanted} dropped: not an input field")),
            Some(name) => {
                snapshot(&mut g, ctx.scene, ctx.nodes, ctx.pool);
                created_base(&mut g, ctx.created_base + ctx.created.len());
                let raw = to_js(value, ctx.pool, &mut g.ctx);
                let sent = call(&mut g.ctx, "__x3d_event", &[JsString::from(name.as_str()).into(), raw, now.into()]);
                self.drain_prints(&mut g);
                match sent {
                    Ok(v) => {
                        events = outputs(&mut g, &v).into_iter().map(|(f, o)| (f, resolve(o, ctx.pool))).collect();
                    }
                    Err(e) => self.note(&g.def, &format!("{name}: {e}")),
                }
                for (n, f, o) in direct_writes(&mut g) {
                    let v = resolve(o, ctx.pool);
                    ctx.direct.push((n, f, v));
                }
                let (created, structure) = structure_taken(&mut g);
                ctx.created.extend(created);
                ctx.structure.extend(structure);
            }
        }
        // Put it back where it was (the order of guests is load order).
        self.guests.push(g);
        let last = self.guests.len() - 1;
        self.guests.swap(gi, last);
        events
    }

    fn events_processed_with(&mut self, node: u32, now: f64, ctx: &mut EventCtx<'_>) -> Vec<(String, Value)> {
        let Some(gi) = self.guests.iter().position(|g| g.anim == node && !g.broken) else { return Vec::new() };
        let mut g = self.guests.swap_remove(gi);
        snapshot(&mut g, ctx.scene, ctx.nodes, ctx.pool);
        created_base(&mut g, ctx.created_base + ctx.created.len());
        let sent = call(&mut g.ctx, "__x3d_processed", &[now.into()]);
        self.drain_prints(&mut g);
        let mut events = Vec::new();
        match sent {
            Ok(v) => events = outputs(&mut g, &v).into_iter().map(|(f, o)| (f, resolve(o, ctx.pool))).collect(),
            Err(e) => self.note(&g.def, &format!("eventsProcessed: {e}")),
        }
        for (n, f, o) in direct_writes(&mut g) {
            let v = resolve(o, ctx.pool);
            ctx.direct.push((n, f, v));
        }
        let (created, structure) = structure_taken(&mut g);
        ctx.created.extend(created);
        ctx.structure.extend(structure);
        self.guests.push(g);
        let last = self.guests.len() - 1;
        self.guests.swap(gi, last);
        events
    }
}
