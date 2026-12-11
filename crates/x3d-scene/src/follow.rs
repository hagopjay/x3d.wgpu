//! X3D 4 Followers (ISO/IEC 19775-1, clause 39): chasers and dampers.
//!
//! 🎨 A follower turns jumps into glides. Route a new position into a PositionDamper's
//! `set_destination` and its `value_changed` slides there; no TimeSensor, no keys.
//!
//! - **Dampers** are a chain of `order` first-order filters with time constant `tau`: each frame,
//!   stage *i* moves toward stage *i − 1* by `1 − e^(−Δt/τ)`, stage 0 being the destination.
//!   Order 1 is a plain exponential approach; higher orders start more gently. A damper stops
//!   (`isActive` FALSE, the value set exactly to the destination) once it is within `tolerance`.
//! - **Chasers** reach the destination in exactly `duration` seconds. Each change of destination
//!   adds a step that eases in over `duration` with S(x) = ½ − ½·cos(πx); the output is the sum of
//!   those steps, so a destination that moves again mid-glide is followed smoothly.
//!
//! Colours move through HSV (the short way round the hue circle), like the colour interpolator;
//! orientations along the shortest arc. `set_value` jumps: the output becomes the value at once,
//! the destination too, and the transition stops.
//!
//! The four MF followers (CoordinateChaser/Damper, TexCoordChaser2D/Damper2D) follow every point of an
//! array at once ([`MfFollower`]): one follower per point, the array sent whole ([`crate::runtime::List`]).

use glam::{Quat, Vec2, Vec3, Vec4};

use crate::runtime::{Value, lerp_color};

/// The kind of value a follower carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Scalar,
    Vec2,
    Vec3,
    Color,
    Rotation,
}

/// One follower value. Scalars and vectors sit in `Vec4`'s first lanes; colours are RGB.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fv {
    Lin(Vec4),
    Color(Vec3),
    Rot(Quat),
}

impl Fv {
    pub fn from_value(kind: Kind, v: Value) -> Option<Self> {
        Some(match (kind, v) {
            (Kind::Scalar, Value::Float(f)) => Fv::Lin(Vec4::new(f, 0.0, 0.0, 0.0)),
            (Kind::Scalar, Value::Int(i)) => Fv::Lin(Vec4::new(i as f32, 0.0, 0.0, 0.0)),
            (Kind::Vec2, Value::Vec2(v)) => Fv::Lin(v.extend(0.0).extend(0.0)),
            (Kind::Vec3, Value::Vec3(v)) => Fv::Lin(v.extend(0.0)),
            (Kind::Color, Value::Vec3(c)) => Fv::Color(c),
            (Kind::Rotation, Value::Rotation(q)) => Fv::Rot(q.normalize()),
            _ => return None,
        })
    }

    pub fn to_value(self, kind: Kind) -> Value {
        match (kind, self) {
            (Kind::Scalar, Fv::Lin(v)) => Value::Float(v.x),
            (Kind::Vec2, Fv::Lin(v)) => Value::Vec2(Vec2::new(v.x, v.y)),
            (_, Fv::Lin(v)) => Value::Vec3(v.truncate()),
            (_, Fv::Color(c)) => Value::Vec3(c),
            (_, Fv::Rot(q)) => Value::Rotation(q),
        }
    }

    /// `self` moved toward `to` by `t` (0 = stay, 1 = arrive).
    fn toward(self, to: Fv, t: f32) -> Fv {
        match (self, to) {
            (Fv::Lin(a), Fv::Lin(b)) => Fv::Lin(a.lerp(b, t)),
            (Fv::Color(a), Fv::Color(b)) => Fv::Color(lerp_color(a, b, t)),
            (Fv::Rot(a), Fv::Rot(b)) => Fv::Rot(a.slerp(b, t).normalize()),
            _ => to,
        }
    }

    fn distance(self, to: Fv) -> f32 {
        match (self, to) {
            (Fv::Lin(a), Fv::Lin(b)) => a.distance(b),
            (Fv::Color(a), Fv::Color(b)) => a.distance(b),
            (Fv::Rot(a), Fv::Rot(b)) => a.angle_between(b),
            _ => f32::MAX,
        }
    }
}

/// A chaser's step: what one change of destination adds, in the value's own space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Step {
    /// Scalar/vector difference, or (h, s, v) for colours, hue the short way round.
    Lin(Vec4),
    /// The rotation from the old destination to the new one.
    Rot(Quat),
}

fn hsv(c: Vec3) -> Vec4 {
    crate::runtime::rgb_to_hsv(c).extend(0.0)
}

fn step_between(from: Fv, to: Fv) -> Step {
    match (from, to) {
        (Fv::Lin(a), Fv::Lin(b)) => Step::Lin(b - a),
        (Fv::Color(a), Fv::Color(b)) => {
            let (mut ha, hb) = (hsv(a), hsv(b));
            // A grey end has no hue: take the other's, as the interpolator does.
            if ha.y <= 0.0 || ha.z <= 0.0 {
                ha.x = hb.x;
            }
            let mut d = hb - ha;
            if hb.y > 0.0 && hb.z > 0.0 {
                d.x -= d.x.round(); // shortest way round the hue circle
            } else {
                d.x = 0.0;
            }
            Step::Lin(d)
        }
        (Fv::Rot(a), Fv::Rot(b)) => {
            let mut d = a.inverse() * b;
            if d.w < 0.0 {
                d = -d; // the short arc
            }
            Step::Rot(d.normalize())
        }
        _ => Step::Lin(Vec4::ZERO),
    }
}

/// `base` plus `s` of `step`.
fn apply(base: Fv, step: Step, s: f32) -> Fv {
    match (base, step) {
        (Fv::Lin(a), Step::Lin(d)) => Fv::Lin(a + d * s),
        (Fv::Color(c), Step::Lin(d)) => {
            let h = hsv(c) + d * s;
            Fv::Color(crate::runtime::hsv_to_rgb(Vec3::new(h.x, h.y.clamp(0.0, 1.0), h.z.max(0.0))))
        }
        (Fv::Rot(q), Step::Rot(d)) => Fv::Rot((q * Quat::IDENTITY.slerp(d, s)).normalize()),
        _ => base,
    }
}

/// The chaser's ease: 0 at the change, 1 after `duration`, smooth at both ends.
fn ease(x: f64) -> f32 {
    let x = x.clamp(0.0, 1.0);
    (0.5 - 0.5 * (std::f64::consts::PI * x).cos()) as f32
}

#[derive(Debug, Clone, PartialEq)]
pub enum Motion {
    Damper {
        tau: f64,
        order: usize,
        tolerance: f32,
        /// stages[0] is the destination; the output is stages[order].
        stages: [Fv; 6],
        last: f64,
    },
    Chaser {
        duration: f64,
        /// The value with every finished step folded in.
        base: Fv,
        /// Steps still easing in: (when, step).
        steps: Vec<(f64, Step)>,
        destination: Fv,
    },
}

/// A follower node's live state.
#[derive(Debug, Clone, PartialEq)]
pub struct Follower {
    pub kind: Kind,
    pub motion: Motion,
    pub active: bool,
    /// The value last sent (so a stopping follower sends its exact end value once).
    pub value: Fv,
}

impl Follower {
    pub fn damper(kind: Kind, tau: f64, order: i32, tolerance: f32, value: Fv, destination: Fv, now: f64) -> Self {
        let order = order.clamp(0, 5) as usize;
        let mut stages = [value; 6];
        stages[0] = destination;
        let active = order > 0 && value.distance(destination) > tolerance_or_default(tolerance, kind);
        let value = if order == 0 { destination } else { value };
        Self { kind, motion: Motion::Damper { tau, order, tolerance, stages, last: now }, active, value }
    }

    pub fn chaser(kind: Kind, duration: f64, value: Fv, destination: Fv, now: f64) -> Self {
        let step = step_between(value, destination);
        let moving = value.distance(destination) > 1e-6;
        Self {
            kind,
            motion: Motion::Chaser {
                duration,
                base: value,
                steps: if moving { vec![(now, step)] } else { Vec::new() },
                destination,
            },
            active: moving,
            value,
        }
    }

    /// An event arrives; returns the events it sends at once.
    pub fn receive(&mut self, field: &str, v: Value, now: f64) -> Vec<(&'static str, Value)> {
        let Some(x) = Fv::from_value(self.kind, v) else { return Vec::new() };
        let kind = self.kind;
        match field {
            "destination" => {
                let was = self.active;
                match &mut self.motion {
                    Motion::Damper { stages, last, order, tolerance, .. } => {
                        stages[0] = x;
                        if !was {
                            *last = now;
                        }
                        let tol = tolerance_or_default(*tolerance, kind);
                        self.active = *order > 0 && stages[1..=*order].iter().any(|s| s.distance(x) > tol);
                        if *order == 0 {
                            self.value = x;
                            return vec![("value", x.to_value(kind))];
                        }
                    }
                    Motion::Chaser { base, steps, destination, duration } => {
                        if *duration <= 0.0 {
                            (*base, *destination) = (x, x);
                            steps.clear();
                            self.value = x;
                            return vec![("value", x.to_value(kind))];
                        }
                        // A destination routed in every frame (from an interpolator, say) only
                        // starts a new step when it changes.
                        if destination.distance(x) <= 1e-7 {
                            return Vec::new();
                        }
                        steps.push((now, step_between(*destination, x)));
                        *destination = x;
                        self.active = true;
                    }
                }
                if self.active && !was { vec![("isActive", Value::Bool(true))] } else { Vec::new() }
            }
            "value" => {
                match &mut self.motion {
                    Motion::Damper { stages, .. } => *stages = [x; 6],
                    Motion::Chaser { base, steps, destination, .. } => {
                        (*base, *destination) = (x, x);
                        steps.clear();
                    }
                }
                self.value = x;
                let mut out = vec![("value", x.to_value(kind))];
                if std::mem::replace(&mut self.active, false) {
                    out.push(("isActive", Value::Bool(false)));
                }
                out
            }
            _ => Vec::new(),
        }
    }

    /// One frame at `now`: the events an active follower sends.
    pub fn tick(&mut self, now: f64) -> Vec<(&'static str, Value)> {
        if !self.active {
            return Vec::new();
        }
        let kind = self.kind;
        let (value, done) = match &mut self.motion {
            Motion::Damper { tau, order, tolerance, stages, last } => {
                let dt = (now - *last).max(0.0);
                *last = now;
                let keep = if *tau <= 0.0 { 0.0 } else { (-dt / *tau).exp() as f32 };
                for i in 1..=*order {
                    stages[i] = stages[i - 1].toward(stages[i], keep);
                }
                let tol = tolerance_or_default(*tolerance, kind);
                let dest = stages[0];
                let done = stages[1..=*order].iter().all(|s| s.distance(dest) <= tol);
                if done {
                    *stages = [dest; 6];
                }
                (stages[*order], done)
            }
            Motion::Chaser { duration, base, steps, destination } => {
                // Fold the steps that have finished easing in into the base.
                let d = duration.max(1e-9);
                steps.retain(|&(t, step)| {
                    let finished = now - t >= d;
                    if finished {
                        *base = apply(*base, step, 1.0);
                    }
                    !finished
                });
                let mut out = *base;
                for &(t, step) in steps.iter() {
                    out = apply(out, step, ease((now - t) / d));
                }
                let done = steps.is_empty();
                if done {
                    *base = *destination; // exact, whatever rounding the steps gathered
                    out = *destination;
                }
                (out, done)
            }
        };
        self.value = value;
        let mut events = vec![("value", value.to_value(kind))];
        if done {
            self.active = false;
            events.push(("isActive", Value::Bool(false)));
        }
        events
    }
}

/// An MF follower: one [`Follower`] per point. A destination with a different number of points starts
/// the new points where they are going.
#[derive(Debug, Clone, PartialEq)]
pub struct MfFollower {
    /// How a new point starts (value and destination are replaced at once).
    pub template: Follower,
    pub points: Vec<Follower>,
    pub active: bool,
}

impl MfFollower {
    pub fn new(template: Follower, value: &[Fv], destination: &[Fv], now: f64) -> Self {
        let mut points: Vec<Follower> = value.iter().map(|&v| template.jumped(v, now)).collect();
        for (i, &d) in destination.iter().enumerate() {
            match points.get_mut(i) {
                Some(p) => {
                    p.receive("destination", d.to_value(template.kind), now);
                }
                None => points.push(template.jumped(d, now)),
            }
        }
        points.truncate(destination.len().max(value.len()));
        let active = points.iter().any(|p| p.active);
        Self { template, points, active }
    }

    pub fn kind(&self) -> Kind {
        self.template.kind
    }

    /// An array arrives on `field`; returns (the array to send now, the new `isActive` if it changed).
    pub fn receive(&mut self, field: &str, items: &[Fv], now: f64) -> (Option<Vec<Fv>>, Option<bool>) {
        let kind = self.kind();
        let mut send = false;
        match field {
            "destination" => {
                self.points.truncate(items.len());
                for (i, &x) in items.iter().enumerate() {
                    match self.points.get_mut(i) {
                        Some(p) => {
                            send |= p.receive("destination", x.to_value(kind), now).iter().any(|e| e.0 == "value");
                        }
                        None => {
                            self.points.push(self.template.jumped(x, now));
                            send = true;
                        }
                    }
                }
            }
            "value" => {
                self.points = items.iter().map(|&x| self.template.jumped(x, now)).collect();
                send = true;
            }
            _ => return (None, None),
        }
        let active = self.points.iter().any(|p| p.active);
        let changed = (active != self.active).then_some(active);
        self.active = active;
        (send.then(|| self.values()), changed)
    }

    /// One frame: (the array, if any point moved; `isActive` FALSE when the last point arrived).
    pub fn tick(&mut self, now: f64) -> (Option<Vec<Fv>>, Option<bool>) {
        if !self.active {
            return (None, None);
        }
        for p in &mut self.points {
            p.tick(now);
        }
        let active = self.points.iter().any(|p| p.active);
        self.active = active;
        (Some(self.values()), (!active).then_some(false))
    }

    pub fn values(&self) -> Vec<Fv> {
        self.points.iter().map(|p| p.value).collect()
    }
}

impl Follower {
    /// A copy of this follower standing still at `x`.
    fn jumped(&self, x: Fv, now: f64) -> Follower {
        let mut f = self.clone();
        f.receive("value", x.to_value(self.kind), now);
        if let Motion::Damper { last, .. } = &mut f.motion {
            *last = now;
        }
        f
    }
}

/// The MF followers: (name, point kind, damper).
pub fn mf_kind_of(name: &str) -> Option<(Kind, bool)> {
    Some(match name {
        "CoordinateChaser" => (Kind::Vec3, false),
        "CoordinateDamper" => (Kind::Vec3, true),
        "TexCoordChaser2D" => (Kind::Vec2, false),
        "TexCoordDamper2D" => (Kind::Vec2, true),
        _ => return None,
    })
}

/// X3D's `tolerance = -1` means "the browser picks": a thousandth, in the value's units (radians for rotations).
fn tolerance_or_default(t: f32, _kind: Kind) -> f32 {
    if t < 0.0 { 1e-3 } else { t }
}

/// The follower node names, with what they carry, and whether they are dampers.
pub fn kind_of(name: &str) -> Option<(Kind, bool)> {
    Some(match name {
        "ScalarChaser" => (Kind::Scalar, false),
        "ScalarDamper" => (Kind::Scalar, true),
        "PositionChaser" => (Kind::Vec3, false),
        "PositionDamper" => (Kind::Vec3, true),
        "PositionChaser2D" => (Kind::Vec2, false),
        "PositionDamper2D" => (Kind::Vec2, true),
        "ColorChaser" => (Kind::Color, false),
        "ColorDamper" => (Kind::Color, true),
        "OrientationChaser" => (Kind::Rotation, false),
        "OrientationDamper" => (Kind::Rotation, true),
        _ => return None,
    })
}

/// The fourteen followers the runtime runs.
pub const FOLLOWERS: &[&str] = &[
    "CoordinateChaser",
    "CoordinateDamper",
    "TexCoordChaser2D",
    "TexCoordDamper2D",
    "ScalarChaser",
    "ScalarDamper",
    "PositionChaser",
    "PositionDamper",
    "PositionChaser2D",
    "PositionDamper2D",
    "ColorChaser",
    "ColorDamper",
    "OrientationChaser",
    "OrientationDamper",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar(v: Value) -> f32 {
        match v {
            Value::Float(f) => f,
            _ => panic!("{v:?}"),
        }
    }

    fn value_of(events: &[(&str, Value)]) -> Option<Value> {
        events.iter().find(|(f, _)| *f == "value").map(|(_, v)| *v)
    }

    #[test]
    fn a_first_order_damper_is_an_exponential() {
        let s = |x| Fv::Lin(Vec4::new(x, 0.0, 0.0, 0.0));
        let mut d = Follower::damper(Kind::Scalar, 0.5, 1, -1.0, s(0.0), s(0.0), 0.0);
        d.receive("destination", Value::Float(10.0), 0.0);
        let mut t = 0.0;
        let mut last = 0.0;
        for _ in 0..30 {
            t += 1.0 / 60.0;
            last = scalar(value_of(&d.tick(t)).unwrap());
        }
        let expect = 10.0 * (1.0 - (-0.5f64 / 0.5).exp()) as f32;
        assert!((last - expect).abs() < 1e-3, "{last} vs {expect}");
    }

    #[test]
    fn a_damper_stops_exactly_on_its_destination() {
        let s = |x| Fv::Lin(Vec4::new(x, 0.0, 0.0, 0.0));
        let mut d = Follower::damper(Kind::Scalar, 0.1, 3, -1.0, s(0.0), s(1.0), 0.0);
        let mut events = Vec::new();
        for k in 1..600 {
            events = d.tick(f64::from(k) / 60.0);
            if !d.active {
                break;
            }
        }
        assert!(!d.active);
        assert_eq!(value_of(&events), Some(Value::Float(1.0)));
        assert!(events.contains(&("isActive", Value::Bool(false))));
    }

    #[test]
    fn a_chaser_arrives_in_its_duration_with_a_smooth_start() {
        let s = |x| Fv::Lin(Vec4::new(x, 0.0, 0.0, 0.0));
        let mut c = Follower::chaser(Kind::Scalar, 2.0, s(0.0), s(0.0), 0.0);
        c.receive("destination", Value::Float(4.0), 0.0);
        let early = scalar(value_of(&c.tick(0.1)).unwrap());
        let mid = scalar(value_of(&c.tick(1.0)).unwrap());
        assert!(early > 0.0 && early < 0.04, "eases in: {early}");
        assert!((mid - 2.0).abs() < 1e-5, "halfway at half the duration: {mid}");
        let end = c.tick(2.0);
        assert_eq!(value_of(&end), Some(Value::Float(4.0)));
        assert!(!c.active);
    }

    #[test]
    fn a_chaser_retargeted_mid_glide_ends_on_the_new_destination() {
        let s = |x| Fv::Lin(Vec4::new(x, 0.0, 0.0, 0.0));
        let mut c = Follower::chaser(Kind::Scalar, 1.0, s(0.0), s(0.0), 0.0);
        c.receive("destination", Value::Float(1.0), 0.0);
        let a = scalar(value_of(&c.tick(0.5)).unwrap());
        c.receive("destination", Value::Float(-1.0), 0.5);
        let b = scalar(value_of(&c.tick(0.55)).unwrap());
        assert!((b - a).abs() < 0.1, "no jump when retargeted: {a} → {b}");
        let mut last = Vec::new();
        let mut t = 0.55;
        while c.active {
            t += 0.05;
            last = c.tick(t);
        }
        assert!(t <= 1.55, "done one duration after the last change");
        assert_eq!(value_of(&last), Some(Value::Float(-1.0)));
    }

    #[test]
    fn orientation_chaser_takes_the_short_way() {
        let a = Quat::from_rotation_y(0.1);
        let b = Quat::from_rotation_y(-0.1);
        let mut c = Follower::chaser(Kind::Rotation, 1.0, Fv::Rot(a), Fv::Rot(a), 0.0);
        c.receive("destination", Value::Rotation(-b), 0.0); // same rotation, other hemisphere
        let Some(Value::Rotation(mid)) = value_of(&c.tick(0.5)) else { panic!() };
        assert!(mid.angle_between(Quat::IDENTITY) < 0.01, "passes through identity, not the long arc");
    }

    #[test]
    fn colour_damper_goes_through_hsv() {
        let mut d = Follower::damper(Kind::Color, 0.2, 1, -1.0, Fv::Color(Vec3::X), Fv::Color(Vec3::X), 0.0);
        d.receive("destination", Value::Vec3(Vec3::Z), 0.0);
        let Some(Value::Vec3(c)) = value_of(&d.tick(0.2 * std::f64::consts::LN_2)) else { panic!() };
        // Half way from red to blue in HSV is magenta, not RGB's dark purple.
        assert!(c.x > 0.9 && c.z > 0.9 && c.y < 0.05, "{c}");
    }

    #[test]
    fn set_value_jumps_and_stops() {
        let s = |x| Fv::Lin(Vec4::new(x, 0.0, 0.0, 0.0));
        let mut c = Follower::chaser(Kind::Scalar, 1.0, s(0.0), s(5.0), 0.0);
        assert!(c.active);
        let out = c.receive("value", Value::Float(2.0), 0.3);
        assert_eq!(value_of(&out), Some(Value::Float(2.0)));
        assert!(!c.active && c.tick(0.4).is_empty());
    }
}
