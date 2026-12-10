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
//! An event into field `f` calls the function `f(value, timestamp)` (for an inputOutput field, `set_f`),
//! then `eventsProcessed()`. Every output field the code assigned (or changed in place, `pos.x = 1`) sends
//! its value as an event, in the same cascade. `initialize()` runs at load; what it sends leaves in the
//! first frame.
//!
//! Not yet: SFNode fields and `directOutput` (the script sees `null` and cannot reach the scene),
//! `Browser.createX3DFromString` and friends, MF events (an MF field works as data inside the script but
//! cannot be sent), `prepareEvents`, `shutdown`.
//!
//! 🦀 A runaway loop is stopped by Boa's loop-iteration limit, and its error is logged like any other.

use boa_engine::object::builtins::JsArray;
use boa_engine::{Context, JsString, JsValue, Source};
use glam::{Quat, Vec2, Vec3, Vec4};

use crate::runtime::{LOAD_TIME, ScriptHost, Value, field_name};
use crate::scene::{Scene, ScriptField};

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
}

struct Guest {
    anim: u32,
    def: String,
    fields: Vec<ScriptField>,
    ctx: Context,
    /// Its code didn't load: it takes no events.
    broken: bool,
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
    /// What Scripts printed, and their errors, one line each, oldest first (the last [`LOG_LINES`]).
    pub log: Vec<String>,
}

impl JsHost {
    /// Load every ECMAScript Script of `scene` and run its `initialize()`. `load` reads a `.js` url
    /// (relative to the scene) when the code is not inline; `|_| None` for none.
    pub fn new(scene: &Scene, mut load: impl FnMut(&str) -> Option<Vec<u8>>) -> Self {
        let mut host = Self { guests: Vec::new(), pending: Vec::new(), log: Vec::new() };
        for decl in scene.scripts.iter().filter(|d| d.is_ecmascript()) {
            let code = decl.source.clone().or_else(|| {
                let url = decl.js_url()?;
                String::from_utf8(load(url)?).ok()
            });
            let mut ctx = Context::default();
            ctx.runtime_limits_mut().set_loop_iteration_limit(LOOP_LIMIT);
            let mut guest =
                Guest { anim: decl.anim, def: decl.def.clone(), fields: decl.fields.clone(), ctx, broken: false };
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
                guest.ctx.eval(Source::from_bytes(code.as_bytes()))
            });
            if let Err(e) = loaded {
                host.note(&guest.def, &format!("did not load: {e}"));
                guest.broken = true;
                host.guests.push(guest);
                continue;
            }
            let sent =
                call(&mut guest.ctx, "__x3d_lifecycle", &[JsString::from("initialize").into(), LOAD_TIME.into()]);
            host.drain_prints(&mut guest);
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
    let nums: Vec<f32> = array(ctx, v).iter().map(|x| x.as_number().unwrap_or(0.0) as f32).collect();
    let n = |i: usize| nums.get(i).copied().unwrap_or(0.0);
    let num = || v.as_number().or_else(|| v.as_boolean().map(|b| f64::from(u8::from(b))));
    Some(Out::Value(match ty {
        "SFBool" => Value::Bool(v.as_boolean().or_else(|| num().map(|x| x != 0.0))?),
        "SFInt32" => Value::Int(num()? as i32),
        "SFFloat" | "SFDouble" => Value::Float(num()? as f32),
        "SFTime" => Value::Time(num()?),
        "SFString" => return Some(Out::Text(v.as_string()?.to_std_string_escaped())),
        "SFVec2f" | "SFVec2d" => Value::Vec2(Vec2::new(n(0), n(1))),
        "SFVec3f" | "SFVec3d" | "SFColor" => Value::Vec3(Vec3::new(n(0), n(1), n(2))),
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

/// An event value as the flat JS value `__x3d_wrap` turns into a field of type `ty`.
fn to_js(v: Value, strings: &[String], ctx: &mut Context) -> JsValue {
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
        Value::Vec4(v) => list(&v.to_array(), ctx),
        Value::Rotation(q) => {
            let (axis, angle) = q.to_axis_angle();
            list(&[axis.x, axis.y, axis.z, angle], ctx)
        }
        Value::Str(i) => JsString::from(strings.get(i as usize).map_or("", String::as_str)).into(),
    }
}

fn resolve(out: Out, strings: &mut Vec<String>) -> Value {
    match out {
        Out::Value(v) => v,
        Out::Text(s) => crate::envsense::intern(strings, &s),
    }
}

impl ScriptHost for JsHost {
    fn take_pending(&mut self) -> Vec<(u32, String, Value)> {
        self.take_pending_with(&mut Vec::new())
    }

    fn event(&mut self, node: u32, field: &str, value: Value, now: f64) -> Vec<(String, Value)> {
        self.event_with(node, field, value, now, &mut Vec::new())
    }

    fn take_pending_with(&mut self, strings: &mut Vec<String>) -> Vec<(u32, String, Value)> {
        std::mem::take(&mut self.pending).into_iter().map(|(n, f, o)| (n, f, resolve(o, strings))).collect()
    }

    fn event_with(
        &mut self,
        node: u32,
        field: &str,
        value: Value,
        now: f64,
        strings: &mut Vec<String>,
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
                let raw = to_js(value, strings, &mut g.ctx);
                let sent = call(&mut g.ctx, "__x3d_event", &[JsString::from(name.as_str()).into(), raw, now.into()]);
                self.drain_prints(&mut g);
                match sent {
                    Ok(v) => {
                        events = outputs(&mut g, &v).into_iter().map(|(f, o)| (f, resolve(o, strings))).collect();
                    }
                    Err(e) => self.note(&g.def, &format!("{name}: {e}")),
                }
            }
        }
        // Put it back where it was (the order of guests is load order).
        self.guests.push(g);
        let last = self.guests.len() - 1;
        self.guests.swap(gi, last);
        events
    }
}
