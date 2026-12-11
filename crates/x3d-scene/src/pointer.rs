//! Pointing-device sensors: picking, TouchSensor, and the drag sensors.
//!
//! 🎨 **How X3D pointing works.** A TouchSensor, PlaneSensor, CylinderSensor or
//! SphereSensor senses the geometry of its *siblings* (everything else under
//! its parent group). When the pointer is over a shape, the sensors nearest
//! to it in the scene graph (the lowest enabled ones on the path from the root)
//! are "over"; pressing the button there grabs them until it comes up, wherever
//! the pointer goes meanwhile. A TouchSensor reports where the ray hits
//! (`hitPoint`, `hitNormal`, `hitTexCoord`) and sends `touchTime` when the
//! button comes up still over its geometry. The drag sensors turn the motion
//! into a translation (PlaneSensor: in a plane), or a rotation (CylinderSensor:
//! about an axis; SphereSensor: free), in the sensor's own coordinate system.
//!
//! A host turns a mouse position into a ray (the renderer's camera can) and
//! calls [`Scene::pointer`] on every move, press and release.

use std::borrow::Cow;

use glam::{Mat4, Quat, Vec2, Vec3};

use crate::runtime::{AnimNode, Behaviour, Changes, Value};
use crate::scene::{Scene, Topology};

/// A pointing-device sensor above a draw: its event-graph node and how many grouping levels above the shape it sits
/// (0 = beside it). A draw lists its sensors nearest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SensorRef {
    pub id: u32,
    pub level: u32,
}

/// The node names this module runs.
pub const POINTER_SENSORS: &[&str] =
    &["TouchSensor", "GeoTouchSensor", "PlaneSensor", "CylinderSensor", "SphereSensor"];

/// What a pointer did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointerKind {
    /// The button went down.
    Down,
    /// The pointer moved (button up or down).
    Move,
    /// The button came up.
    Up,
}

/// Where a ray met the scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// Index into [`Scene::draws`].
    pub draw: u32,
    /// Along the ray, in units of the (normalised) direction.
    pub distance: f32,
    /// World space.
    pub point: Vec3,
    /// World space, unit length, facing the ray.
    pub normal: Vec3,
    /// The (s, t) texture coordinate there, before the material's texture matrix.
    pub texcoord: Vec2,
}

/// What one [`Scene::pointer`] call did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Pointed {
    pub changes: Changes,
    /// A sensor is under the pointer or holds it: the host should not navigate with this drag.
    pub captured: bool,
    /// The events the sensors sent: (event-graph node, field in normal form, value).
    pub events: Vec<(u32, &'static str, Value)>,
}

/// Which sensors are over the pointer and which hold it (pressed on).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PointerState {
    pub over: Vec<u32>,
    pub grabbed: Vec<u32>,
}

/// The kind of a drag sensor, with its fields.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DragKind {
    Plane { min: Vec2, max: Vec2, offset: Vec3 },
    Cylinder { disk_angle: f32, min_angle: f32, max_angle: f32, offset: f32 },
    Sphere { offset: Quat },
}

/// A PlaneSensor, CylinderSensor or SphereSensor.
#[derive(Debug, Clone, PartialEq)]
pub struct Drag {
    pub kind: DragKind,
    /// The transform node whose space is the sensor's (its parent's).
    pub node: u32,
    pub enabled: bool,
    pub auto_offset: bool,
    /// X3D 4: turns the plane (PlaneSensor) or the axis (CylinderSensor).
    pub axis_rotation: Quat,
    pub over: bool,
    pub active: bool,
    grab: Option<Grab>,
}

/// The state of one drag, fixed when the button goes down.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Grab {
    /// World → the sensor's (axis-rotated) space, as it was at the press.
    to_local: Mat4,
    /// The press point in that space.
    start: Vec3,
    mode: Mode,
    /// The last translation / rotation sent (for autoOffset).
    last: Option<Value>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Plane,
    /// CylinderSensor seen along its axis: turn like a dial in the plane y = start.y.
    Disk,
    /// CylinderSensor seen from the side: the pointer slides along the front of a cylinder of this radius, in the plane
    /// through the press point facing the viewer; `tangent` is the way it turns.
    Cylinder {
        radius: f32,
        normal: Vec3,
        tangent: Vec3,
    },
    Sphere {
        radius: f32,
    },
}

impl Drag {
    pub fn new(kind: DragKind, node: u32, enabled: bool, auto_offset: bool, axis_rotation: Quat) -> Self {
        Self { kind, node, enabled, auto_offset, axis_rotation, over: false, active: false, grab: None }
    }

    /// The button went down with a ray along `d` hitting `hit` (world space). `frame` is the sensor's
    /// local → world matrix.
    fn press(&mut self, frame: Mat4, d: Vec3, hit: Vec3) {
        let rotation = if matches!(self.kind, DragKind::Sphere { .. }) { Quat::IDENTITY } else { self.axis_rotation };
        let to_local = (frame * Mat4::from_quat(rotation)).inverse();
        let start = to_local.transform_point3(hit);
        let dir = to_local.transform_vector3(d).normalize_or(Vec3::NEG_Z);
        let mode = match self.kind {
            DragKind::Plane { .. } => Mode::Plane,
            DragKind::Cylinder { disk_angle, .. } => {
                // The angle between the line of sight and the axis.
                let angle = dir.y.abs().clamp(0.0, 1.0).acos();
                let horizontal = Vec3::new(-dir.x, 0.0, -dir.z);
                if angle < disk_angle || horizontal.length() < 1e-4 {
                    Mode::Disk
                } else {
                    let normal = horizontal.normalize();
                    let radius = Vec2::new(start.x, start.z).length().max(1e-3);
                    Mode::Cylinder { radius, normal, tangent: Vec3::new(normal.z, 0.0, -normal.x) }
                }
            }
            DragKind::Sphere { .. } => Mode::Sphere { radius: start.length().max(1e-3) },
        };
        self.grab = Some(Grab { to_local, start, mode, last: None });
    }

    /// The pointer moved while pressed: the new translation or rotation.
    fn track(&mut self, o: Vec3, d: Vec3) -> Vec<(&'static str, Value)> {
        let axis = self.axis_rotation;
        let kind = self.kind;
        let Some(g) = self.grab.as_mut() else { return Vec::new() };
        let (lo, ld) = (g.to_local.transform_point3(o), g.to_local.transform_vector3(d));
        let mut out = Vec::new();
        match (kind, g.mode) {
            (DragKind::Plane { min, max, offset }, _) => {
                let Some(p) = plane_hit(lo, ld, Vec3::Z, g.start.z) else { return out };
                let mut t = p - g.start + axis.inverse() * offset;
                if min.x <= max.x {
                    t.x = t.x.clamp(min.x, max.x);
                }
                if min.y <= max.y {
                    t.y = t.y.clamp(min.y, max.y);
                }
                out.push(("trackPoint", Value::Vec3(axis * p)));
                let v = Value::Vec3(axis * t);
                out.push(("translation", v));
                g.last = Some(v);
            }
            (DragKind::Cylinder { min_angle, max_angle, offset, .. }, mode) => {
                let (p, turn) = match mode {
                    Mode::Disk => {
                        let Some(p) = plane_hit(lo, ld, Vec3::Y, g.start.y) else { return out };
                        let angle = |v: Vec3| (-v.z).atan2(v.x);
                        let mut a = angle(p) - angle(g.start);
                        a = (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
                        (p, a)
                    }
                    Mode::Cylinder { radius, normal, tangent } => {
                        let Some(p) = plane_hit(lo, ld, normal, normal.dot(g.start)) else { return out };
                        (p, (p - g.start).dot(tangent) / radius)
                    }
                    _ => return out,
                };
                let mut a = turn + offset;
                if min_angle <= max_angle {
                    a = a.clamp(min_angle, max_angle);
                }
                out.push(("trackPoint", Value::Vec3(axis * p)));
                out.push(("rotation", Value::Rotation(Quat::from_axis_angle(axis * Vec3::Y, a))));
                g.last = Some(Value::Float(a));
            }
            (DragKind::Sphere { offset }, Mode::Sphere { radius }) => {
                let p = sphere_hit(lo, ld, radius);
                let q = Quat::from_rotation_arc(g.start.normalize(), p.normalize()) * offset;
                out.push(("trackPoint", Value::Vec3(p)));
                let v = Value::Rotation(q.normalize());
                out.push(("rotation", v));
                g.last = Some(v);
            }
            _ => {}
        }
        out
    }

    /// The button came up: with autoOffset, the last value becomes the offset.
    fn release(&mut self) -> Vec<(&'static str, Value)> {
        let Some(g) = self.grab.take() else { return Vec::new() };
        let Some(last) = g.last.filter(|_| self.auto_offset) else { return Vec::new() };
        let v = match (&mut self.kind, last) {
            (DragKind::Plane { offset, .. }, Value::Vec3(t)) => {
                *offset = t;
                Value::Vec3(t)
            }
            (DragKind::Cylinder { offset, .. }, Value::Float(a)) => {
                *offset = a;
                Value::Float(a)
            }
            (DragKind::Sphere { offset }, Value::Rotation(q)) => {
                *offset = q;
                Value::Rotation(q)
            }
            _ => return Vec::new(),
        };
        vec![("offset", v)]
    }

    /// An event arrives at the sensor.
    pub(crate) fn receive(&mut self, field: &str, v: Value) {
        match (field, v, &mut self.kind) {
            ("enabled", Value::Bool(b), _) => {
                self.enabled = b;
                if !b {
                    (self.over, self.active, self.grab) = (false, false, None);
                }
            }
            ("autoOffset", Value::Bool(b), _) => self.auto_offset = b,
            ("offset", Value::Vec3(t), DragKind::Plane { offset, .. }) => *offset = t,
            ("offset", Value::Float(a), DragKind::Cylinder { offset, .. }) => *offset = a,
            ("offset", Value::Rotation(q), DragKind::Sphere { offset }) => *offset = q,
            _ => {}
        }
    }
}

/// Where the ray meets the plane `n · p = c` (either side), if it does.
fn plane_hit(o: Vec3, d: Vec3, n: Vec3, c: f32) -> Option<Vec3> {
    let denom = n.dot(d);
    if denom.abs() < 1e-8 {
        return None;
    }
    let t = (c - n.dot(o)) / denom;
    (t >= 0.0).then(|| o + d * t)
}

/// Where the ray meets the sphere of radius `r` around the origin (the near side), or, when it misses, the point of
/// the sphere nearest to the ray.
fn sphere_hit(o: Vec3, d: Vec3, r: f32) -> Vec3 {
    let d = d.normalize_or(Vec3::NEG_Z);
    let b = o.dot(d);
    let c = o.length_squared() - r * r;
    let disc = b * b - c;
    if disc >= 0.0 {
        let t = -b - disc.sqrt();
        let t = if t >= 0.0 { t } else { -b + disc.sqrt() };
        if t >= 0.0 {
            return o + d * t;
        }
    }
    let closest = o - d * b;
    closest.normalize_or(Vec3::Y) * r
}

/// Möller–Trumbore, both sides: (t, u, v).
fn triangle(o: Vec3, d: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<(f32, f32, f32)> {
    let (e1, e2) = (b - a, c - a);
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let s = o - a;
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = d.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    (t > 0.0).then_some((t, u, v))
}

/// Ray against box: the entry distance, if it hits at or before `far`.
fn slab(o: Vec3, d: Vec3, min: Vec3, max: Vec3, far: f32) -> Option<f32> {
    let inv = d.recip();
    let (a, b) = ((min - o) * inv, (max - o) * inv);
    let (lo, hi) = (a.min(b), a.max(b));
    let near = lo.max_element().max(0.0);
    let exit = hi.min_element().min(far);
    (near <= exit).then_some(near)
}

impl Scene {
    /// The nearest shown triangle along the ray from `origin` in direction `dir` (world space). Lines and points
    /// are not hit; LOD levels are chosen as for a camera at `origin`.
    pub fn pick(&self, origin: Vec3, dir: Vec3) -> Option<Hit> {
        let dir = dir.normalize_or_zero();
        if dir == Vec3::ZERO {
            return None;
        }
        let mut best: Option<(f32, u32, usize, f32, f32)> = None;
        for (i, d) in self.draws.iter().enumerate() {
            // Only layer 0 is picked (it is the one the viewer's camera sees).
            if d.mesh.topology != Topology::Triangles
                || d.layer != 0
                || !self.switched_on(&d.switches)
                || !d.lod.iter().all(|t| t.active(origin))
            {
                continue;
            }
            // t is the same along the local ray (the direction is transformed, not renormalised).
            let inv = d.transform.inverse();
            let (o, v) = (inv.transform_point3(origin), inv.transform_vector3(dir));
            let far = best.map_or(f32::INFINITY, |b| b.0);
            let b = d.mesh.bounds;
            if b.is_empty() || slab(o, v, b.min - 1e-5, b.max + 1e-5, far).is_none() {
                continue;
            }
            let pos = |k: u32| Vec3::from(d.mesh.vertices[k as usize].position);
            let tris: Box<dyn Iterator<Item = [u32; 3]>> = if d.mesh.indices.is_empty() {
                Box::new((0..d.mesh.vertices.len() as u32 / 3).map(|t| [3 * t, 3 * t + 1, 3 * t + 2]))
            } else {
                Box::new(d.mesh.indices.chunks_exact(3).map(|c| [c[0], c[1], c[2]]))
            };
            for (k, [a, b, c]) in tris.enumerate() {
                if let Some((t, u, w)) = triangle(o, v, pos(a), pos(b), pos(c)) {
                    if best.is_none_or(|b| t < b.0) {
                        best = Some((t, i as u32, k, u, w));
                    }
                }
            }
        }
        let (t, draw, k, u, w) = best?;
        let d = &self.draws[draw as usize];
        let idx = |j: usize| if d.mesh.indices.is_empty() { (3 * k + j) as u32 } else { d.mesh.indices[3 * k + j] };
        let vx = |j: usize| &d.mesh.vertices[idx(j) as usize];
        let (a, b, c) = (vx(0), vx(1), vx(2));
        let bary = |f: fn(&crate::scene::Vertex) -> Vec3| f(a) * (1.0 - u - w) + f(b) * u + f(c) * w;
        let mut n = bary(|x| Vec3::from(x.normal));
        if n.length_squared() < 1e-12 {
            let (pa, pb, pc) = (Vec3::from(a.position), Vec3::from(b.position), Vec3::from(c.position));
            n = (pb - pa).cross(pc - pa);
        }
        let mut normal = (d.transform.inverse().transpose().transform_vector3(n)).normalize_or(-dir);
        if normal.dot(dir) > 0.0 {
            normal = -normal;
        }
        let tc = bary(|x| Vec3::from(x.texcoord));
        Some(Hit { draw, distance: t, point: origin + dir * t, normal, texcoord: tc.truncate() })
    }

    /// The Anchor whose contents the ray from `origin` along `dir` meets first, if any.
    pub fn anchor_at(&self, origin: Vec3, dir: Vec3) -> Option<&crate::scene::Anchor> {
        if self.anchors.is_empty() {
            return None;
        }
        let hit = self.pick(origin, dir)?;
        self.anchors.get(self.draws[hit.draw as usize].anchor? as usize)
    }

    /// The Viewpoint an Anchor's `#name` means: by DEF, or else by description.
    pub fn viewpoint_named(&self, name: &str) -> Option<usize> {
        self.viewpoints
            .iter()
            .position(|v| v.def == name)
            .or_else(|| self.viewpoints.iter().position(|v| v.description == name))
    }

    /// Does any pointing-device sensor sit in the scene?
    pub fn has_pointer_sensors(&self) -> bool {
        self.draws.iter().any(|d| !d.sensors.is_empty())
    }

    /// The sensors a pointer over draw `draw` reaches: the enabled ones nearest to it (all of that level).
    pub fn sensors_over(&self, draw: u32) -> Vec<u32> {
        let Some(d) = self.draws.get(draw as usize) else { return Vec::new() };
        let enabled = |id: u32| match self.animation.nodes.get(id as usize) {
            Some(AnimNode::Behaviour(Behaviour::TouchSensor { enabled, .. })) => *enabled,
            Some(AnimNode::Behaviour(Behaviour::Drag(s))) => s.enabled,
            _ => false,
        };
        let Some(level) = d.sensors.iter().find(|s| enabled(s.id)).map(|s| s.level) else { return Vec::new() };
        d.sensors.iter().filter(|s| s.level == level && enabled(s.id)).map(|s| s.id).collect()
    }

    /// The pointer moved, or its button went down or up, with the ray from `origin` along `dir` (world space) under it,
    /// at `t` seconds after loading. Sensors send their events and the cascade they start runs.
    pub fn pointer(&mut self, origin: Vec3, dir: Vec3, kind: PointerKind, t: f64) -> Pointed {
        let dir = dir.normalize_or(Vec3::NEG_Z);
        let hit = if self.has_pointer_sensors() { self.pick(origin, dir) } else { None };
        let under = hit.map(|h| self.sensors_over(h.draw)).unwrap_or_default();
        let mut state = std::mem::take(&mut self.animation.pointer);
        let mut events: Vec<(u32, &'static str, Value)> = Vec::new();

        // isOver: while grabbed, only the grabbed sensors follow the pointer.
        let now_over: Vec<u32> = if state.grabbed.is_empty() {
            under.clone()
        } else {
            state.grabbed.iter().copied().filter(|s| under.contains(s)).collect()
        };
        for &s in state.over.iter().filter(|s| !now_over.contains(s)) {
            if self.set_over(s, false) {
                events.push((s, "isOver", Value::Bool(false)));
            }
        }
        for &s in now_over.iter().filter(|s| !state.over.contains(s)) {
            if self.set_over(s, true) {
                events.push((s, "isOver", Value::Bool(true)));
            }
        }
        state.over = now_over.clone();

        // Where a TouchSensor is hit, in its own space.
        if let Some(h) = hit {
            for &s in &now_over {
                if let Some(AnimNode::Behaviour(Behaviour::TouchSensor { node, geo, .. })) =
                    self.animation.nodes.get(s as usize)
                {
                    if let (Some(system), Some(frame)) = (geo, self.geo) {
                        let c = system.from_geocentric(frame.to_geocentric(h.point.as_dvec3()));
                        events.push((s, "hitGeoCoord", Value::Vec3d(c)));
                    }
                    let world = self.nodes[*node as usize].world;
                    let inv = world.inverse();
                    // Normals go back with the transpose of the local → world matrix.
                    let n = world.transpose().transform_vector3(h.normal).normalize_or(Vec3::Z);
                    events.push((s, "hitPoint", Value::Vec3(inv.transform_point3(h.point))));
                    events.push((s, "hitNormal", Value::Vec3(n)));
                    events.push((s, "hitTexCoord", Value::Vec2(h.texcoord)));
                }
            }
        }

        match kind {
            PointerKind::Down if state.grabbed.is_empty() => {
                for &s in &under {
                    let world = |n: u32| self.nodes[n as usize].world;
                    match self.animation.nodes.get_mut(s as usize) {
                        Some(AnimNode::Behaviour(Behaviour::TouchSensor { active, .. })) => *active = true,
                        Some(AnimNode::Behaviour(Behaviour::Drag(d))) => {
                            let frame = world(d.node);
                            d.active = true;
                            if let Some(h) = hit {
                                d.press(frame, dir, h.point);
                            }
                        }
                        _ => continue,
                    }
                    events.push((s, "isActive", Value::Bool(true)));
                }
                state.grabbed = under.clone();
            }
            PointerKind::Move => {
                for &s in &state.grabbed {
                    if let Some(AnimNode::Behaviour(Behaviour::Drag(d))) = self.animation.nodes.get_mut(s as usize) {
                        events.extend(d.track(origin, dir).into_iter().map(|(f, v)| (s, f, v)));
                    }
                }
            }
            PointerKind::Up => {
                let now = crate::runtime::LOAD_TIME + t.max(0.0);
                for s in std::mem::take(&mut state.grabbed) {
                    match self.animation.nodes.get_mut(s as usize) {
                        Some(AnimNode::Behaviour(Behaviour::TouchSensor { active, over, .. })) => {
                            *active = false;
                            events.push((s, "isActive", Value::Bool(false)));
                            if *over {
                                events.push((s, "touchTime", Value::Time(now)));
                            }
                        }
                        Some(AnimNode::Behaviour(Behaviour::Drag(d))) => {
                            d.active = false;
                            events.push((s, "isActive", Value::Bool(false)));
                            events.extend(d.release().into_iter().map(|(f, v)| (s, f, v)));
                        }
                        _ => {}
                    }
                }
                // Back to plain hovering: whatever is under the pointer now.
                for &s in state.over.iter().filter(|s| !under.contains(s)) {
                    if self.set_over(s, false) {
                        events.push((s, "isOver", Value::Bool(false)));
                    }
                }
                for &s in under.iter().filter(|s| !state.over.contains(s)) {
                    if self.set_over(s, true) {
                        events.push((s, "isOver", Value::Bool(true)));
                    }
                }
                state.over = under.clone();
            }
            PointerKind::Down => {}
        }
        let captured = !state.grabbed.is_empty() || !under.is_empty();
        self.animation.pointer = state;
        let from = events.iter().map(|&(n, f, v)| (n, Cow::Borrowed(f), v)).collect();
        let changes = self.send(from, t);
        Pointed { changes, captured, events }
    }

    /// Set a sensor's isOver; true if it changed.
    fn set_over(&mut self, s: u32, to: bool) -> bool {
        match self.animation.nodes.get_mut(s as usize) {
            Some(AnimNode::Behaviour(Behaviour::TouchSensor { over, .. })) => std::mem::replace(over, to) != to,
            Some(AnimNode::Behaviour(Behaviour::Drag(d))) => std::mem::replace(&mut d.over, to) != to,
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rays_meet_triangles_from_both_sides() {
        let (a, b, c) = (Vec3::new(-1.0, -1.0, 0.0), Vec3::new(1.0, -1.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        let front = triangle(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z, a, b, c).unwrap();
        assert!((front.0 - 5.0).abs() < 1e-5);
        assert!(triangle(Vec3::new(0.0, 0.0, -5.0), Vec3::Z, a, b, c).is_some());
        assert!(triangle(Vec3::new(3.0, 0.0, 5.0), Vec3::NEG_Z, a, b, c).is_none());
        assert!(triangle(Vec3::new(0.0, 0.0, 5.0), Vec3::Z, a, b, c).is_none(), "behind the origin");
    }

    #[test]
    fn a_missed_sphere_still_gives_a_point_on_it() {
        let p = sphere_hit(Vec3::new(5.0, 0.0, 10.0), Vec3::NEG_Z, 2.0);
        assert!((p.length() - 2.0).abs() < 1e-5 && p.x > 1.9, "{p}");
        let p = sphere_hit(Vec3::new(0.0, 0.0, 10.0), Vec3::NEG_Z, 2.0);
        assert!((p - Vec3::new(0.0, 0.0, 2.0)).length() < 1e-5, "{p}");
    }

    #[test]
    fn a_plane_sensor_follows_and_clamps() {
        let kind = DragKind::Plane { min: Vec2::new(-1.0, 0.0), max: Vec2::new(1.0, 0.0), offset: Vec3::ZERO };
        let mut d = Drag::new(kind, 0, true, true, Quat::IDENTITY);
        let eye = Vec3::new(0.0, 0.0, 10.0);
        d.press(Mat4::IDENTITY, Vec3::NEG_Z, Vec3::ZERO);
        let out = d.track(eye, (Vec3::new(3.0, 2.0, 0.0) - eye).normalize());
        assert_eq!(out[1].1, Value::Vec3(Vec3::new(1.0, 0.0, 0.0)), "x clamped to 1, y held at 0");
        assert_eq!(d.release(), vec![("offset", Value::Vec3(Vec3::new(1.0, 0.0, 0.0)))]);
    }
}
