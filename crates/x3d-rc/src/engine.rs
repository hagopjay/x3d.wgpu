//! The running scene: x3d-scene's event graph with an ECMAScript host, stepped one tick at a time.
//! Each tick turns into field updates for the [`World`]: the events nodes sent, and the values
//! their routes delivered, in the order the cascade produced them.

use glam::{Quat, Vec2, Vec3, Vec4};
use x3d_scene::ecmascript::JsHost;
use x3d_scene::runtime::{LOAD_TIME, List, Pool, Value};

use crate::uom::Access;
use crate::value::{Kind, Val, shape};
use crate::world::World;

pub struct Engine {
    scene: x3d_scene::Scene,
    host: JsHost,
}

/// One field update of a tick: (node, canonical field, value).
pub type Update = (usize, String, Val);

impl Engine {
    /// Load `xml`, giving every DEF an event-graph node so writes reach it, routed or not.
    pub fn load(xml: &str, world: &World) -> Result<Self, String> {
        let names: Vec<String> = world
            .defs
            .keys()
            .filter(|d| !d.contains('"'))
            .map(|d| format!("\"{}\"", d.replace('&', "&amp;").replace('\'', "&apos;").replace('<', "&lt;")))
            .collect();
        let sync = format!("<WorldInfo><MetadataString name='sync' value='{}'/></WorldInfo></Scene>", names.join(" "));
        let prepared = match xml.rfind("</Scene>") {
            Some(i) => format!("{}{}{}", &xml[..i], sync, &xml[i + "</Scene>".len()..]),
            None => xml.to_owned(),
        };
        let scene = x3d_scene::parse_str(&prepared).map_err(|e| e.to_string())?;
        let host = JsHost::new(&scene, |_| None);
        Ok(Self { scene, host })
    }

    /// Give each outputOnly field that has no value yet the one the engine says it holds at load
    /// ([`x3d_scene::runtime::Scene::initial_value`]: an interpolator's `value_changed` is
    /// `keyValue[0]`, a sensor's `isActive` FALSE, …). Fields the engine keeps no state for stay unset.
    pub fn seed_outputs(&mut self, world: &mut World) {
        for n in &mut world.nodes {
            let Some(def) = n.def.clone() else { continue };
            for f in &n.fields {
                if f.access != Access::OutputOnly || n.values.contains_key(&f.name) {
                    continue;
                }
                let Some(v) = self.scene.initial_value(&def, &f.name) else { continue };
                if let Some(val) = from_engine(&f.ty, v, &self.scene.animation.pool) {
                    n.values.insert(f.name.clone(), val);
                }
            }
        }
        self.scene.animation.pool.lists.clear();
    }

    /// One tick at scene time `t` (seconds since load) with `sends` delivered first.
    pub fn step(&mut self, t: f64, sends: &[(usize, String, Val)], world: &World) -> Vec<Update> {
        self.scene.animation.pool.lists.clear();
        let mut out: Vec<Update> = Vec::new();
        let mut engine_sends = Vec::new();
        for (node, field, v) in sends {
            out.push((*node, field.clone(), v.clone()));
            let Some(def) = world.nodes.get(*node).and_then(|n| n.def.clone()) else { continue };
            let Some(ty) = world.nodes[*node].fields.iter().find(|f| &f.name == field).map(|f| f.ty.clone()) else {
                continue;
            };
            if let Some(ev) = to_engine(&ty, v, &mut self.scene.animation.pool) {
                engine_sends.push((def, field.clone(), ev));
            }
        }
        let (_, trace) = self.scene.step_traced(LOAD_TIME + t.max(0.0), &engine_sends, Some(&mut self.host));
        let anim = &self.scene.animation;
        // A node echoes a write it takes as its output: that is the write, already listed (and the
        // echo may have gone through another form, a quaternion for an SFRotation, say).
        let mut echoes: Vec<(usize, String)> = sends.iter().map(|(n, f, _)| (*n, f.clone())).collect();
        for (def, field, v) in trace {
            let Some(&from) = world.defs.get(&def) else { continue };
            if let Some((name, ty)) = output_field(world, from, &field) {
                let val = from_engine(&ty, v, &anim.pool)
                    .or_else(|| node_names(world, &ty, v, &anim.pool));
                if let Some(val) = val {
                    match echoes.iter().position(|(n, f)| *n == from && *f == name) {
                        Some(i) => {
                            echoes.remove(i);
                        }
                        None => out.push((from, name.clone(), val.clone())),
                    }
                    // What the file's routes from that field delivered.
                    for (rf, rff, to, tf) in &world.routes {
                        if *rf != from || *rff != name {
                            continue;
                        }
                        let def = &world.nodes[*to].fields.iter().find(|f| &f.name == tf);
                        if let Some(d) = def {
                            if d.access == Access::InputOutput && d.ty == ty {
                                out.push((*to, tf.clone(), val.clone()));
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

/// An SFNode / MFNode event: x3d-scene's Scripts send the DEF names of the nodes.
fn node_names(world: &World, ty: &str, v: Value, pool: &Pool) -> Option<Val> {
    let sh = shape(ty)?;
    if sh.kind != Kind::Node {
        return None;
    }
    let Some(List::Str(names)) = pool.get(v) else { return None };
    let nodes: Vec<Option<usize>> = names.iter().filter_map(|n| world.defs.get(n).map(|&i| Some(i))).collect();
    Some(Val::N(if sh.mf { nodes } else { vec![nodes.first().copied().flatten()] }))
}

/// The stored field an event out of `node.field` (normal form) reports.
fn output_field(world: &World, node: usize, field: &str) -> Option<(String, String)> {
    let n = world.nodes.get(node)?;
    let f =
        n.fields.iter().find(|f| f.name == field && f.access.readable()).or_else(|| {
            n.fields.iter().find(|f| f.name == format!("{field}_changed") && f.access == Access::OutputOnly)
        })?;
    Some((f.name.clone(), f.ty.clone()))
}

fn axis_angle(v: &[f32]) -> Quat {
    let axis = Vec3::new(v[0], v[1], v[2]);
    if axis.length_squared() < 1e-20 { Quat::IDENTITY } else { Quat::from_axis_angle(axis.normalize(), v[3]) }
}

fn rotation(q: Quat) -> [f32; 4] {
    let (axis, angle) = q.normalize().to_axis_angle();
    [axis.x, axis.y, axis.z, angle]
}

/// A value in x3d-scene's event form (MF values go into the pool).
pub fn to_engine(ty: &str, v: &Val, pool: &mut Pool) -> Option<Value> {
    let sh = shape(ty)?;
    let base = &ty[2..];
    if !sh.mf {
        return Some(match (base, v) {
            ("Bool", Val::B(x)) => Value::Bool(*x.first()?),
            ("Int32", Val::I(x)) => Value::Int(*x.first()?),
            ("Float", Val::F(x)) => Value::Float(*x.first()?),
            ("Double", Val::D(x)) => Value::Float(*x.first()? as f32),
            ("Time", Val::D(x)) => Value::Time(*x.first()?),
            ("String", Val::S(x)) => pool.string(x.first()?),
            ("Vec2f", Val::F(x)) => Value::Vec2(Vec2::from_slice(x)),
            ("Vec3f" | "Color", Val::F(x)) => Value::Vec3(Vec3::from_slice(x)),
            ("Vec4f" | "ColorRGBA", Val::F(x)) => Value::Vec4(Vec4::from_slice(x)),
            ("Rotation", Val::F(x)) => Value::Rotation(axis_angle(x)),
            ("Vec3d", Val::D(x)) => Value::Vec3d(glam::DVec3::new(x[0], x[1], x[2])),
            _ => return None,
        });
    }
    let list = match (base, v) {
        ("Bool", Val::B(x)) => List::Bool(x.clone()),
        ("Int32", Val::I(x)) => List::Int(x.clone()),
        ("Float", Val::F(x)) => List::Float(x.clone()),
        // MFDouble keeps f64 (MetadataDouble stores it as a time list; float lists are converted on arrival).
        ("Double", Val::D(x)) => List::Time(x.clone()),
        ("Time", Val::D(x)) => List::Time(x.clone()),
        ("String", Val::S(x)) => List::Str(x.clone()),
        ("Vec2f", Val::F(x)) => List::Vec2(x.chunks_exact(2).map(Vec2::from_slice).collect()),
        ("Vec3f" | "Color", Val::F(x)) => List::Vec3(x.chunks_exact(3).map(Vec3::from_slice).collect()),
        ("Vec4f" | "ColorRGBA", Val::F(x)) => List::Vec4(x.chunks_exact(4).map(Vec4::from_slice).collect()),
        ("Rotation", Val::F(x)) => List::Rotation(x.chunks_exact(4).map(axis_angle).collect()),
        _ => return None,
    };
    Some(pool.list(list))
}

/// An x3d-scene event value as a value of field type `ty`.
pub fn from_engine(ty: &str, v: Value, pool: &Pool) -> Option<Val> {
    let sh = shape(ty)?;
    let f = |xs: &[f32]| -> Val {
        if sh.kind == Kind::Double { Val::D(xs.iter().map(|&x| f64::from(x)).collect()) } else { Val::F(xs.to_vec()) }
    };
    Some(match v {
        Value::Bool(b) => Val::B(vec![b]),
        Value::Int(i) => Val::I(vec![i]),
        Value::Float(x) => f(&[x]),
        Value::Time(t) => {
            if sh.kind == Kind::Float {
                Val::F(vec![t as f32])
            } else {
                Val::D(vec![t])
            }
        }
        Value::Vec2(a) => f(&a.to_array()),
        Value::Vec3(a) => f(&a.to_array()),
        Value::Vec3d(a) => Val::D(a.to_array().to_vec()),
        Value::Vec4(a) => f(&a.to_array()),
        Value::Rotation(q) => f(&rotation(q)),
        Value::Str(_) => Val::S(vec![pool.text(v)?.to_owned()]),
        Value::List(_) => match pool.get(v)? {
            List::Bool(x) => Val::B(x.clone()),
            List::Int(x) => Val::I(x.clone()),
            List::Float(x) => f(x),
            List::Time(x) => Val::D(x.clone()),
            List::Vec2(x) => f(&x.iter().flat_map(|a| a.to_array()).collect::<Vec<_>>()),
            List::Vec3(x) => f(&x.iter().flat_map(|a| a.to_array()).collect::<Vec<_>>()),
            List::Vec4(x) => f(&x.iter().flat_map(|a| a.to_array()).collect::<Vec<_>>()),
            List::Rotation(x) => f(&x.iter().flat_map(|&q| rotation(q)).collect::<Vec<_>>()),
            List::Str(x) => {
                if sh.kind == Kind::Node {
                    return None;
                }
                Val::S(x.clone())
            }
        },
    })
    .filter(|val| {
        let list = matches!(v, Value::List(_));
        sh.mf == list && (sh.mf || val.len() == sh.width) && (!sh.mf || val.len() % sh.width == 0)
    })
    .filter(|val| match (sh.kind, val) {
        (Kind::Node, _) => false,
        (Kind::Bool, Val::B(_)) | (Kind::Int, Val::I(_)) | (Kind::Str, Val::S(_)) => true,
        (Kind::Float, Val::F(_)) | (Kind::Double, Val::D(_)) => true,
        _ => false,
    })
}
