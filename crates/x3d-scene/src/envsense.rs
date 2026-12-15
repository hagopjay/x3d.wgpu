//! Environmental sensors (ProximitySensor, VisibilitySensor, TransformSensor) and
//! keyboard sensors (KeySensor, StringSensor).
//!
//! 🎨 **Where their input comes from.** A TimeSensor only needs the clock. These
//! need what the *viewer* is doing: where the camera is ([`Scene::set_viewer`]),
//! what it can see (its view-projection matrix), and which keys are down
//! ([`Scene::key`]). A host hands those over every frame, and the next cascade
//! ([`Scene::advance`]) turns them into events, at the same timestamp as the
//! clocks, so `enterTime` and a TimeSensor started by it agree.
//!
//! A TransformSensor needs no viewer: it watches another node of the scene (its
//! `targetObject`) move through its box.

use std::borrow::Cow;

use glam::{Mat4, Quat, Vec3, Vec4};

use crate::runtime::{AnimNode, Animation, Behaviour, Value};
use crate::scene::Scene;

/// Where the viewer is, what it looks along, and what it sees (world space).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewer {
    pub position: Vec3,
    pub orientation: Quat,
    /// Projection × view: a box that no clip plane of it keeps out is visible.
    pub view_proj: Mat4,
}

/// Which environmental sensor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EnvKind {
    Proximity,
    Visibility,
    /// `target`: the transform node (index into [`Scene::nodes`]) of its `targetObject`,
    /// or `None` when it has none the loader could place.
    Transform {
        target: Option<u32>,
    },
    /// A Collision group: its box is its children's (or its proxy's) bounds grown by the avatar's radius;
    /// the viewer inside it is a collision (`isActive`, `collideTime`). Navigation is not stopped.
    Collision,
}

/// One ProximitySensor, VisibilitySensor or TransformSensor.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvSensor {
    pub kind: EnvKind,
    /// The transform node it sits in: `center` and `size` are in its space.
    pub node: u32,
    pub center: Vec3,
    pub size: Vec3,
    pub enabled: bool,
    pub active: bool,
    /// The last `position_changed` / `orientation_changed` sent, to send only changes.
    last: Option<(Vec3, Quat)>,
    /// A GeoProximitySensor: it also sends `geoCoord_changed`, the viewer in this system (scene frame second).
    pub geo: Option<(crate::geo::GeoSystem, crate::geo::GeoFrame)>,
}

impl EnvSensor {
    pub fn new(kind: EnvKind, node: u32, center: Vec3, size: Vec3, enabled: bool) -> Self {
        Self { kind, node, center, size, enabled, active: false, last: None, geo: None }
    }

    /// A box with a zero (or negative) side senses nothing (19775-1 22.2.1).
    fn has_box(&self) -> bool {
        self.size.cmpgt(Vec3::ZERO).all()
    }

    fn inside(&self, local: Vec3) -> bool {
        ((local - self.center).abs() - self.size * 0.5).cmple(Vec3::ZERO).all()
    }

    pub(crate) fn receive(&mut self, field: &str, v: Value, now: f64) -> Vec<(&'static str, Value)> {
        match field {
            "enabled" => {
                if let Some(x) = v.boolean() {
                    self.enabled = x;
                    // Disabling an active sensor ends what it sensed, now: isActive FALSE and the exit time.
                    // (inputOutput: the new value goes on as enabled_changed, 4.4.2.2.)
                    let mut out = vec![("enabled", v)];
                    if !x && std::mem::take(&mut self.active) {
                        self.last = None;
                        out.push(("isActive", Value::Bool(false)));
                        if self.kind != EnvKind::Collision {
                            out.push(("exitTime", Value::Time(now)));
                        }
                    }
                    return out;
                }
            }
            "center" => {
                if let Some(c) = v.vec3() {
                    self.center = c;
                    return vec![("center", v)];
                }
            }
            "size" => {
                if let Some(s) = v.vec3() {
                    self.size = s;
                    return vec![("size", v)];
                }
            }
            _ => {}
        }
        Vec::new()
    }

    /// This frame's events, given the transform tree and the viewer.
    fn sense(
        &mut self,
        worlds: &dyn Fn(u32) -> Option<Mat4>,
        viewer: Option<&Viewer>,
        now: f64,
    ) -> Vec<(&'static str, Value)> {
        let mut out = Vec::new();
        let Some(world) = worlds(self.node) else { return out };
        if self.kind == EnvKind::Collision {
            let touching = self.enabled
                && self.has_box()
                && viewer.is_some_and(|v| self.inside(world.inverse().transform_point3(v.position)));
            if touching != self.active {
                self.active = touching;
                out.push(("isActive", Value::Bool(touching)));
                if touching {
                    out.push(("collideTime", Value::Time(now)));
                }
            }
            return out;
        }
        // What is inside, and where it is in the sensor's space (Proximity and Transform).
        let (inside, pose) = if !self.enabled || !self.has_box() {
            (false, None)
        } else {
            match self.kind {
                EnvKind::Proximity => match viewer {
                    Some(v) => {
                        let inv = world.inverse();
                        let p = inv.transform_point3(v.position);
                        let (_, r, _) = inv.to_scale_rotation_translation();
                        (self.inside(p), Some((p, (r * v.orientation).normalize())))
                    }
                    None => (false, None),
                },
                EnvKind::Transform { target } => match target.and_then(worlds) {
                    Some(t) => {
                        let rel = world.inverse() * t;
                        let (_, r, p) = rel.to_scale_rotation_translation();
                        (self.inside(p), Some((p, r.normalize())))
                    }
                    None => (false, None),
                },
                EnvKind::Visibility => (viewer.is_some_and(|v| self.visible(v.view_proj * world)), None),
                EnvKind::Collision => (false, None), // answered above
            }
        };
        // A TransformSensor leaving reports where the target went, for the pose outputs that changed
        // (22.4.2, as x3d-cpp's oracle reads it).
        let leaving = !inside && self.active && matches!(self.kind, EnvKind::Transform { .. });
        if inside != self.active {
            self.active = inside;
            out.push(("isActive", Value::Bool(inside)));
            out.push(if inside { ("enterTime", Value::Time(now)) } else { ("exitTime", Value::Time(now)) });
        }
        if let (true, Some((p, r))) = (inside || leaving, pose) {
            let (lp, lr) = self.last.map_or((None, None), |(p, r)| (Some(p), Some(r)));
            if lp.is_none_or(|q| q.distance_squared(p) > 1e-12) {
                out.push(("position", Value::Vec3(p)));
                if let Some((system, frame)) = &self.geo {
                    let at = world.transform_point3(p).as_dvec3();
                    out.push(("geoCoord", Value::Vec3d(system.from_geocentric(frame.to_geocentric(at)))));
                }
            }
            if lr.is_none_or(|q| q.dot(r).abs() < 1.0 - 1e-7) {
                out.push(("orientation", Value::Rotation(r)));
            }
            self.last = Some((p, r));
        }
        if !inside {
            self.last = None;
        }
        out
    }

    /// Whether the box, through `clip` (projection × view × the sensor's world), can be on screen:
    /// it is hidden only when all eight corners are outside one clip plane.
    fn visible(&self, clip: Mat4) -> bool {
        let h = self.size * 0.5;
        let corners: Vec<Vec4> = (0..8)
            .map(|i| {
                let s = Vec3::new(
                    if i & 1 == 0 { -1.0 } else { 1.0 },
                    if i & 2 == 0 { -1.0 } else { 1.0 },
                    if i & 4 == 0 { -1.0 } else { 1.0 },
                );
                clip * (self.center + h * s).extend(1.0)
            })
            .collect();
        // wgpu clip space: −w ≤ x, y ≤ w and 0 ≤ z ≤ w.
        let planes: [fn(Vec4) -> bool; 6] =
            [|c| c.x < -c.w, |c| c.x > c.w, |c| c.y < -c.w, |c| c.y > c.w, |c| c.z < 0.0, |c| c.z > c.w];
        !planes.iter().any(|out| corners.iter().all(|&c| out(c)))
    }
}

pub(crate) fn intern(strings: &mut Vec<String>, s: &str) -> Value {
    let i = match strings.iter().position(|x| x == s) {
        Some(i) => i,
        None => {
            strings.push(s.to_owned());
            strings.len() - 1
        }
    };
    Value::Str(i as u32)
}

/// A key as a host reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    /// A printable character.
    Char(char),
    /// An X3D action key, by its `actionKeyPress` code: F1–F12 = 1–12, HOME 13, END 14,
    /// PGUP 15, PGDN 16, UP 17, DOWN 18, LEFT 19, RIGHT 20.
    Action(i32),
    Shift,
    Control,
    Alt,
    /// Ends a StringSensor's string.
    Enter,
    /// Deletes a StringSensor's last character (when `deletionAllowed`).
    Backspace,
}

impl Key {
    pub const F1: i32 = 1;
    pub const HOME: i32 = 13;
    pub const END: i32 = 14;
    pub const PGUP: i32 = 15;
    pub const PGDN: i32 = 16;
    pub const UP: i32 = 17;
    pub const DOWN: i32 = 18;
    pub const LEFT: i32 = 19;
    pub const RIGHT: i32 = 20;

    /// A browser `KeyboardEvent.key` ("a", "Enter", "ArrowUp", "F3"…) as a key, or `None` for one X3D has no
    /// name for (Tab, Escape, Meta…).
    pub fn from_dom(key: &str) -> Option<Self> {
        let mut chars = key.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            return Some(Self::Char(c));
        }
        Some(match key {
            "Enter" => Self::Enter,
            "Backspace" => Self::Backspace,
            "Shift" => Self::Shift,
            "Control" => Self::Control,
            "Alt" => Self::Alt,
            "Home" => Self::Action(Self::HOME),
            "End" => Self::Action(Self::END),
            "PageUp" => Self::Action(Self::PGUP),
            "PageDown" => Self::Action(Self::PGDN),
            "ArrowUp" => Self::Action(Self::UP),
            "ArrowDown" => Self::Action(Self::DOWN),
            "ArrowLeft" => Self::Action(Self::LEFT),
            "ArrowRight" => Self::Action(Self::RIGHT),
            f => match f.strip_prefix('F')?.parse::<i32>().ok()? {
                n @ 1..=12 => Self::Action(n),
                _ => return None,
            },
        })
    }
}

/// A KeySensor's state.
#[derive(Debug, Clone, PartialEq)]
pub struct KeySensor {
    pub enabled: bool,
    /// Keys held down (any kind), for `isActive`.
    held: Vec<Key>,
}

impl KeySensor {
    pub fn new(enabled: bool) -> Self {
        Self { enabled, held: Vec::new() }
    }
}

/// A StringSensor's state.
#[derive(Debug, Clone, PartialEq)]
pub struct StringSensor {
    pub enabled: bool,
    pub deletion_allowed: bool,
    pub active: bool,
    pub text: String,
}

impl StringSensor {
    pub fn new(enabled: bool, deletion_allowed: bool) -> Self {
        Self { enabled, deletion_allowed, active: false, text: String::new() }
    }
}

impl Animation {
    /// `s` as an event value (strings are kept in [`Animation::strings`]).
    pub fn intern(&mut self, s: &str) -> Value {
        self.pool.string(s)
    }

    /// The text of a [`Value::Str`].
    pub fn string(&self, v: Value) -> Option<&str> {
        self.pool.text(v)
    }

    /// After a cascade's writes: TransformSensors (22.4.2) and ProximitySensors (22.4.1) send what changed, in
    /// the timestamp of the event that moved their target, their frame or the viewer.
    pub(crate) fn sense_after(
        &mut self,
        worlds: &dyn Fn(u32) -> Option<Mat4>,
        now: f64,
    ) -> Vec<(u32, Cow<'static, str>, Value)> {
        let mut out = Vec::new();
        let viewer = self.viewer;
        for (i, node) in self.nodes.iter_mut().enumerate() {
            if let AnimNode::Behaviour(Behaviour::Env(s)) = node
                && matches!(s.kind, EnvKind::Transform { .. } | EnvKind::Proximity)
            {
                out.extend(
                    s.sense(worlds, viewer.as_ref(), now).into_iter().map(|(f, v)| (i as u32, Cow::Borrowed(f), v)),
                );
            }
        }
        out
    }

    /// Step 1 of a cascade: environmental and keyboard sensors send what changed.
    pub(crate) fn sense(
        &mut self,
        worlds: &dyn Fn(u32) -> Option<Mat4>,
        now: f64,
    ) -> Vec<(u32, Cow<'static, str>, Value)> {
        let mut queue = Vec::new();
        let viewer = self.viewer;
        for (i, node) in self.nodes.iter_mut().enumerate() {
            // TransformSensors look after the cascade (see `sense_transforms`).
            if let AnimNode::Behaviour(Behaviour::Env(s)) = node
                && !matches!(s.kind, EnvKind::Transform { .. })
            {
                for (f, v) in s.sense(worlds, viewer.as_ref(), now) {
                    queue.push((i as u32, Cow::Borrowed(f), v));
                }
            }
        }
        // One key per cascade (the cascade runs again while keys wait).
        let keys: Vec<(Key, bool)> = if self.keys.is_empty() { Vec::new() } else { vec![self.keys.remove(0)] };
        let Self { nodes, pool, .. } = self;
        let strings = &mut pool.strings;
        for (key, down) in keys {
            for (i, node) in nodes.iter_mut().enumerate() {
                let i = i as u32;
                let mut send = |f: &'static str, v: Value| queue.push((i, Cow::Borrowed(f), v));
                match node {
                    AnimNode::Behaviour(Behaviour::Key(k)) if k.enabled => {
                        let was = !k.held.is_empty();
                        if down {
                            if !k.held.contains(&key) {
                                k.held.push(key);
                            }
                        } else {
                            k.held.retain(|h| *h != key);
                        }
                        let is = !k.held.is_empty();
                        if is && !was {
                            send("isActive", Value::Bool(true));
                        }
                        let mut text = |c: char| intern(strings, &c.to_string());
                        let (press, release) = ("keyPress", "keyRelease");
                        let pick = |d: bool| if d { press } else { release };
                        match key {
                            Key::Char(c) => send(pick(down), text(c)),
                            Key::Enter => send(pick(down), text('\n')),
                            Key::Backspace => send(pick(down), text('\u{8}')),
                            Key::Action(a) => {
                                send(if down { "actionKeyPress" } else { "actionKeyRelease" }, Value::Int(a));
                            }
                            Key::Shift => send("shiftKey", Value::Bool(down)),
                            Key::Control => send("controlKey", Value::Bool(down)),
                            Key::Alt => send("altKey", Value::Bool(down)),
                        }
                        if was && !is {
                            send("isActive", Value::Bool(false));
                        }
                    }
                    AnimNode::Behaviour(Behaviour::Strings(s)) if s.enabled && down => match key {
                        Key::Char(c) => {
                            if !s.active {
                                s.active = true;
                                s.text.clear();
                                send("isActive", Value::Bool(true));
                            }
                            s.text.push(c);
                            send("enteredText", intern(strings, &s.text));
                        }
                        Key::Backspace if s.active && s.deletion_allowed => {
                            s.text.pop();
                            send("enteredText", intern(strings, &s.text));
                        }
                        Key::Enter if s.active => {
                            s.active = false;
                            send("finalText", intern(strings, &std::mem::take(&mut s.text)));
                            send("isActive", Value::Bool(false));
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
        queue
    }
}

impl Scene {
    /// Tell the scene where the viewer is and what it sees. The next [`Scene::advance`] runs the
    /// ProximitySensors and VisibilitySensors from it. Hosts call this every frame, before advancing.
    ///
    /// Billboards turn to face it at once: true when one did (its draws moved; tell the renderer, as for
    /// [`crate::runtime::Changes::transforms`]).
    pub fn set_viewer(&mut self, viewer: Viewer) -> bool {
        self.animation.viewer = Some(viewer);
        let turned = self.has_billboards() && self.face_billboards(viewer.position, viewer.orientation * Vec3::Y);
        let sized = self.has_layouts() && self.face_screen_text(viewer.view_proj, viewer.orientation);
        if sized {
            self.update_worlds();
            self.update_light_worlds();
        }
        turned || sized
    }

    /// [`Scene::set_viewport`] then [`Scene::set_viewer`]: a host's every frame, for a window of
    /// `width` × `height` pixels. True if anything moved.
    pub fn set_view(&mut self, viewer: Viewer, width: u32, height: u32) -> bool {
        let laid_out = self.set_viewport(width, height);
        self.set_viewer(viewer) || laid_out
    }

    /// Whether anything turns or resizes with the viewer or the window (Billboards, Layouts,
    /// screen text): a host then calls [`Scene::set_view`] every frame.
    pub fn follows_viewer(&self) -> bool {
        self.has_billboards() || self.has_layouts()
    }

    /// A key went down (`down`) or up. KeySensors and StringSensors send their events in the next
    /// [`Scene::advance`].
    pub fn key(&mut self, key: Key, down: bool) {
        self.animation.keys.push((key, down));
    }

    /// Whether any KeySensor or StringSensor listens: a host may then keep keys from navigation.
    pub fn has_key_sensors(&self) -> bool {
        self.animation.nodes.iter().any(|n| matches!(n, AnimNode::Behaviour(Behaviour::Key(_) | Behaviour::Strings(_))))
    }

    /// The text of a [`Value::Str`] event value.
    pub fn string(&self, v: Value) -> Option<&str> {
        self.animation.string(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dom_keys() {
        assert_eq!(Key::from_dom("a"), Some(Key::Char('a')));
        assert_eq!(Key::from_dom(" "), Some(Key::Char(' ')));
        assert_eq!(Key::from_dom("é"), Some(Key::Char('é')));
        assert_eq!(Key::from_dom("ArrowLeft"), Some(Key::Action(19)));
        assert_eq!(Key::from_dom("F12"), Some(Key::Action(12)));
        assert_eq!(Key::from_dom("F13"), None);
        assert_eq!(Key::from_dom("Tab"), None);
    }

    #[test]
    fn a_zero_box_senses_nothing() {
        let s = EnvSensor::new(EnvKind::Proximity, 0, Vec3::ZERO, Vec3::ZERO, true);
        assert!(!s.has_box());
        let s = EnvSensor::new(EnvKind::Proximity, 0, Vec3::ZERO, Vec3::ONE, true);
        assert!(s.has_box() && s.inside(Vec3::splat(0.5)) && !s.inside(Vec3::new(0.6, 0.0, 0.0)));
    }

    #[test]
    fn a_box_behind_the_camera_is_not_visible() {
        let proj = glam::camera::rh::proj::directx::perspective(1.0, 1.0, 0.1, 100.0);
        let view = glam::camera::rh::view::look_at_mat4(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let mut s = EnvSensor::new(EnvKind::Visibility, 0, Vec3::new(0.0, 0.0, -5.0), Vec3::ONE, true);
        assert!(s.visible(proj * view));
        s.center = Vec3::new(0.0, 0.0, 5.0);
        assert!(!s.visible(proj * view));
        s.center = Vec3::new(50.0, 0.0, -5.0);
        assert!(!s.visible(proj * view));
    }
}
