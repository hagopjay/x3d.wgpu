//! X3D 4 Followers (ISO/IEC 19775-1, clause 39): chasers and dampers.
//!
//! 🎨 A follower turns jumps into glides. Route a new position into a PositionDamper's
//! `set_destination` and its `value_changed` slides there; no TimeSensor, no keys.
//!
//! - **Dampers** (39.3.2) are a chain of `order` first-order filters with time constant `tau`.
//!   Each frame filter *i* moves toward the new output of filter *i − 1* by Equation (5),
//!   o = in + (o_prev − in)·e^(−Δt/τ), filter 0 toward the destination. Before each step the end
//!   test runs on the previous outputs: when every filter is within `tolerance` of its input the
//!   output becomes the destination and `isActive` goes FALSE.
//! - **Chasers** (39.3.1) reach the destination in exactly `duration` seconds. Each change of
//!   destination adds a transition that eases in over `duration` with R(x) = ½ − ½·cos(πx); the
//!   output is the destination before them plus every transition, so a destination that moves
//!   again mid-glide is followed smoothly.
//!
//! The clause's equations are arithmetic on the values: colours move in RGB, orientations along
//! the shortest arc. The follower runs one step per timestamp (39.2): an input that starts a
//! transition, and `set_value`, take that timestamp's place; a destination that arrives while a
//! damper is moving applies from its next step. On the first frame the node reports its initial
//! state (39.3.3): the value when initialValue = initialDestination, else `isActive` TRUE.
//!
//! The four MF followers (CoordinateChaser/Damper, TexCoordChaser2D/Damper2D) carry arrays: the
//! same machine over every point, with one end test over all of them (the largest distance).

use glam::{Quat, Vec2, Vec3, Vec4};

use crate::runtime::Value;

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
            (Fv::Color(a), Fv::Color(b)) => Fv::Color(a.lerp(b, t)),
            (Fv::Rot(a), Fv::Rot(b)) => Fv::Rot(a.slerp(b, t).normalize()),
            _ => to,
        }
    }

    /// The length of the difference (39.3.2), the angle between two orientations.
    fn distance(self, to: Fv) -> f32 {
        match (self, to) {
            (Fv::Lin(a), Fv::Lin(b)) => a.distance(b),
            (Fv::Color(a), Fv::Color(b)) => a.distance(b),
            (Fv::Rot(a), Fv::Rot(b)) => a.angle_between(b),
            _ => f32::MAX,
        }
    }

    /// The same value (orientations within a micro-radian: one rotation has two quaternions).
    fn same(self, to: Fv) -> bool {
        match (self, to) {
            (Fv::Rot(_), Fv::Rot(_)) => self.distance(to) < 1e-6,
            _ => self == to,
        }
    }
}

/// A chaser's transition: what one change of destination adds, in the value's own space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Step {
    /// Scalar, vector or RGB difference.
    Lin(Vec4),
    /// The rotation from the old destination to the new one.
    Rot(Quat),
}

fn step_between(from: Fv, to: Fv) -> Step {
    match (from, to) {
        (Fv::Lin(a), Fv::Lin(b)) => Step::Lin(b - a),
        (Fv::Color(a), Fv::Color(b)) => Step::Lin((b - a).extend(0.0)),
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
        (Fv::Color(c), Step::Lin(d)) => Fv::Color(c + d.truncate() * s),
        (Fv::Rot(q), Step::Rot(d)) => Fv::Rot((q * Quat::IDENTITY.slerp(d, s)).normalize()),
        _ => base,
    }
}

/// The chaser's ease R(x): 0 at the change, 1 after `duration`, smooth at both ends.
fn ease(x: f64) -> f32 {
    let x = x.clamp(0.0, 1.0);
    (0.5 - 0.5 * (std::f64::consts::PI * x).cos()) as f32
}

/// The largest distance between two arrays of points (unequal lengths are far apart).
fn spread(a: &[Fv], b: &[Fv]) -> f32 {
    if a.len() != b.len() {
        return f32::MAX;
    }
    a.iter().zip(b).map(|(p, q)| p.distance(*q)).fold(0.0, f32::max)
}

fn same(a: &[Fv], b: &[Fv]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(p, q)| p.same(*q))
}

#[derive(Debug, Clone, PartialEq)]
pub enum Motion {
    Damper {
        tau: f64,
        order: usize,
        tolerance: f32,
        /// Per point, the outputs of filters 1..=order (index 0 unused); the output is the last.
        stages: Vec<[Fv; 6]>,
        /// When it last stepped (Δt of Equation 5).
        last: f64,
        /// A destination received while moving, applied after this timestamp's step.
        pending: Option<Vec<Fv>>,
    },
    Chaser {
        duration: f64,
        /// The destination before the transitions still easing in.
        base: Vec<Fv>,
        /// Transitions: (when, per point).
        steps: Vec<(f64, Vec<Step>)>,
    },
}

/// What one input or frame sends: the value (if any), then `isActive` (if it changes).
#[derive(Debug, Default)]
struct Out {
    value: Option<Vec<Fv>>,
    active: Option<bool>,
    echo: Option<(&'static str, Value)>,
}

/// A follower node's live state (an SF follower has one point).
#[derive(Debug, Clone, PartialEq)]
pub struct Follower {
    pub kind: Kind,
    pub motion: Motion,
    pub active: bool,
    /// The value last sent, per point.
    pub values: Vec<Fv>,
    pub destination: Vec<Fv>,
    /// The first frame has not run yet: it reports the initial state.
    fresh: bool,
    /// The time of a set_value or a start: no step in that timestamp.
    hold: f64,
    /// The time of the last step (a second cascade in one timestamp does not step again).
    stepped: f64,
    /// A set_value stopped one transition and started the next: `isActive` TRUE at the next step.
    restart: bool,
    /// The `isActive` it last sent (what a set_value stops is what others were told).
    shown: bool,
}

impl Follower {
    pub fn damper(kind: Kind, tau: f64, order: i32, tolerance: f32, value: Fv, destination: Fv, now: f64) -> Self {
        Self::damper_points(kind, tau, order, tolerance, &[value], &[destination], now)
    }

    pub fn chaser(kind: Kind, duration: f64, value: Fv, destination: Fv, _now: f64) -> Self {
        Self::chaser_points(kind, duration, &[value], &[destination])
    }

    fn damper_points(
        kind: Kind,
        tau: f64,
        order: i32,
        tolerance: f32,
        value: &[Fv],
        destination: &[Fv],
        now: f64,
    ) -> Self {
        let order = order.clamp(0, 5) as usize;
        let stages = value.iter().map(|&v| [v; 6]).collect();
        let motion = Motion::Damper { tau, order, tolerance, stages, last: now, pending: None };
        Self::with(kind, motion, value, destination)
    }

    fn chaser_points(kind: Kind, duration: f64, value: &[Fv], destination: &[Fv]) -> Self {
        let motion = Motion::Chaser { duration, base: value.to_vec(), steps: Vec::new() };
        Self::with(kind, motion, value, destination)
    }

    fn with(kind: Kind, motion: Motion, value: &[Fv], destination: &[Fv]) -> Self {
        Self {
            kind,
            motion,
            active: false,
            values: value.to_vec(),
            destination: destination.to_vec(),
            fresh: true,
            hold: f64::NAN,
            stepped: f64::NAN,
            restart: false,
            shown: false,
        }
    }

    /// The value last sent (an SF follower's one point).
    pub fn value(&self) -> Fv {
        self.values.first().copied().unwrap_or(Fv::Lin(Vec4::ZERO))
    }

    /// A damper with order 0 or tau 0 passes its destination straight through (39.3.2).
    fn forwards(&self) -> bool {
        matches!(self.motion, Motion::Damper { tau, order, .. } if order == 0 || tau <= 0.0)
    }

    /// Put every filter (or the chaser's base) at `x`, with no transition.
    fn jump(&mut self, x: &[Fv]) {
        match &mut self.motion {
            Motion::Damper { stages, pending, .. } => {
                *stages = x.iter().map(|&v| [v; 6]).collect();
                *pending = None;
            }
            Motion::Chaser { base, steps, .. } => {
                *base = x.to_vec();
                steps.clear();
            }
        }
        self.values = x.to_vec();
    }

    /// Start a transition from where the follower is toward `destination`, at `now`.
    fn begin(&mut self, now: f64) {
        let dest = self.destination.clone();
        match &mut self.motion {
            Motion::Damper { last, .. } => *last = now,
            Motion::Chaser { base, steps, .. } => {
                let from = base.clone();
                *steps = vec![(now, from.iter().zip(&dest).map(|(&a, &b)| step_between(a, b)).collect())];
            }
        }
        self.active = true;
    }

    /// The first frame (39.3.3): the value when it is already there, else the start of a transition.
    fn start(&mut self, now: f64) -> Out {
        let dest = self.destination.clone();
        if same(&self.values, &dest) || self.forwards() || self.values.len() != dest.len() {
            self.jump(&dest);
            return Out { value: Some(dest), ..Out::default() };
        }
        if let Motion::Damper { tolerance, .. } = self.motion {
            // 39.3.2 (reading): the end test runs at initialization too.
            if tolerance >= 0.0 && spread(&self.values, &dest) <= tolerance {
                self.jump(&dest);
                return Out { value: Some(dest), ..Out::default() };
            }
        }
        self.begin(now);
        Out { active: Some(true), ..Out::default() }
    }

    fn receive_points(&mut self, field: &str, x: &[Fv], now: f64) -> Out {
        match field {
            // 39.3.3: set_value stops any transition and sends the value; a value away from the
            // destination starts a transition back to it (its isActive TRUE waits for the next
            // step when this one sends FALSE: one event per field per timestamp).
            "value" => {
                if self.destination.len() != x.len() {
                    self.destination.resize(x.len(), x.last().copied().unwrap_or(Fv::Lin(Vec4::ZERO)));
                }
                self.jump(x);
                if self.forwards() {
                    self.destination = x.to_vec();
                    return Out { value: Some(x.to_vec()), ..Out::default() };
                }
                let moves = !same(x, &self.destination);
                let was = self.shown;
                self.active = false;
                self.hold = now;
                let mut out = Out { value: Some(x.to_vec()), ..Out::default() };
                if moves {
                    self.begin(now);
                }
                if was {
                    out.active = Some(false);
                    self.restart = moves;
                } else {
                    self.restart = false;
                    if moves {
                        out.active = Some(true);
                    }
                }
                out
            }
            "destination" => {
                if self.forwards() || x.len() != self.values.len() {
                    // Order 0, tau 0, or a different number of points: arrive at once.
                    self.destination = x.to_vec();
                    self.jump(x);
                    let was = std::mem::replace(&mut self.active, false);
                    return Out { value: Some(x.to_vec()), active: was.then_some(false), ..Out::default() };
                }
                match &mut self.motion {
                    Motion::Damper { pending, .. } => {
                        if self.active {
                            // 39.2: the output follows events received at earlier times.
                            if self.stepped == now {
                                self.destination = x.to_vec();
                            } else {
                                *pending = Some(x.to_vec());
                            }
                            return Out::default();
                        }
                        if same(&self.values, x) {
                            self.destination = x.to_vec();
                            return Out::default();
                        }
                        self.destination = x.to_vec();
                        self.begin(now);
                        self.hold = now;
                        Out { active: Some(true), ..Out::default() }
                    }
                    Motion::Chaser { duration, base, steps } => {
                        if same(&self.destination, x) {
                            return Out::default();
                        }
                        // Fold the transitions that are complete into the base, then add this one.
                        let d = duration.max(1e-9);
                        steps.retain(|(t, s)| {
                            let done = now - t >= d;
                            if done {
                                for (b, st) in base.iter_mut().zip(s) {
                                    *b = apply(*b, *st, 1.0);
                                }
                            }
                            !done
                        });
                        steps.push((now, self.destination.iter().zip(x).map(|(&a, &b)| step_between(a, b)).collect()));
                        self.destination = x.to_vec();
                        if self.active {
                            return Out::default();
                        }
                        self.active = true;
                        self.hold = now;
                        Out { active: Some(true), ..Out::default() }
                    }
                }
            }
            _ => Out::default(),
        }
    }

    /// Fields that are not values: tau and tolerance (inputOutput, 39.3.2) take effect at once.
    fn receive_param(&mut self, field: &str, v: Value) -> Out {
        let num = match v {
            Value::Time(t) => Some(t),
            Value::Float(f) => Some(f64::from(f)),
            _ => None,
        };
        let Some(n) = num else { return Out::default() };
        match (&mut self.motion, field) {
            (Motion::Damper { tau, .. }, "tau") => {
                *tau = n.max(0.0);
                Out { echo: Some(("tau", v)), ..Out::default() }
            }
            (Motion::Damper { tolerance, .. }, "tolerance") => {
                *tolerance = n as f32;
                Out { echo: Some(("tolerance", v)), ..Out::default() }
            }
            _ => Out::default(),
        }
    }

    /// One frame at `now`.
    fn tick_points(&mut self, now: f64) -> Out {
        if self.fresh {
            self.fresh = false;
            self.stepped = now;
            return self.start(now);
        }
        if !self.active || self.hold == now || self.stepped == now {
            return Out::default();
        }
        self.stepped = now;
        let restart = std::mem::take(&mut self.restart);
        let dest = self.destination.clone();
        let mut out = Out::default();
        match &mut self.motion {
            Motion::Damper { tau, order, tolerance, stages, last, pending } => {
                let dt = (now - *last).max(0.0);
                *last = now;
                let tol = if *tolerance < 0.0 { 1e-3 } else { *tolerance };
                let n = *order;
                // 39.3.2: the end test, on the outputs before this step.
                let done = stages
                    .iter()
                    .zip(&dest)
                    .all(|(s, &d)| (1..=n).all(|i| s[i].distance(if i == 1 { d } else { s[i - 1] }) <= tol));
                if done {
                    *stages = dest.iter().map(|&v| [v; 6]).collect();
                    self.values = dest.clone();
                    out.value = Some(dest);
                    match pending.take() {
                        // Ends and restarts in one timestamp: still moving, isActive unchanged.
                        Some(p) => self.destination = p,
                        None => {
                            self.active = false;
                            out.active = (!restart).then_some(false);
                        }
                    }
                    return out;
                }
                let keep = (-dt / *tau).exp() as f32;
                for (s, &d) in stages.iter_mut().zip(&dest) {
                    for i in 1..=n {
                        let target = if i == 1 { d } else { s[i - 1] };
                        s[i] = target.toward(s[i], keep);
                    }
                }
                self.values = stages.iter().map(|s| s[n]).collect();
                if let Some(p) = pending.take() {
                    self.destination = p;
                }
            }
            Motion::Chaser { duration, base, steps } => {
                let d = duration.max(1e-9);
                // 39.3.1: duration after the last change every transition is complete.
                if steps.iter().all(|(t, _)| now - t >= d) {
                    *base = dest.clone();
                    steps.clear();
                    self.values = dest.clone();
                    self.active = false;
                    out.value = Some(dest);
                    out.active = (!restart).then_some(false);
                    return out;
                }
                let mut v = base.clone();
                for (t, s) in steps.iter() {
                    let r = ease((now - t) / d);
                    for (o, st) in v.iter_mut().zip(s) {
                        *o = apply(*o, *st, r);
                    }
                }
                self.values = v;
            }
        }
        out.value = Some(self.values.clone());
        if restart {
            out.active = Some(true);
        }
        out
    }

    /// An event arrives; returns the events it sends at once.
    pub fn receive(&mut self, field: &str, v: Value, now: f64) -> Vec<(&'static str, Value)> {
        let out = match Fv::from_value(self.kind, v) {
            Some(x) if matches!(field, "value" | "destination") => self.receive_points(field, &[x], now),
            _ => self.receive_param(field, v),
        };
        let out = self.note(out);
        self.events(&out)
    }

    /// One frame at `now`: the events it sends.
    pub fn tick(&mut self, now: f64) -> Vec<(&'static str, Value)> {
        let out = self.tick_points(now);
        let out = self.note(out);
        self.events(&out)
    }

    fn note(&mut self, out: Out) -> Out {
        if let Some(a) = out.active {
            self.shown = a;
        }
        out
    }

    fn events(&self, out: &Out) -> Vec<(&'static str, Value)> {
        let mut events = Vec::new();
        if let Some(e) = out.echo {
            events.push(e);
        }
        if let Some(v) = out.value.as_ref().and_then(|v| v.first()) {
            events.push(("value", v.to_value(self.kind)));
        }
        if let Some(a) = out.active {
            events.push(("isActive", Value::Bool(a)));
        }
        events
    }
}

/// An MF follower: the same machine over every point of an array.
#[derive(Debug, Clone, PartialEq)]
pub struct MfFollower {
    pub follower: Follower,
}

/// What an MF follower sends: the array, `isActive`, and a tau or tolerance it took.
pub type MfOut = (Option<Vec<Fv>>, Option<bool>, Option<(&'static str, Value)>);

impl MfFollower {
    /// `template` gives the kind and the damper or chaser settings.
    pub fn new(template: &Follower, value: &[Fv], destination: &[Fv], now: f64) -> Self {
        let follower = match template.motion {
            Motion::Damper { tau, order, tolerance, .. } => {
                Follower::damper_points(template.kind, tau, order as i32, tolerance, value, destination, now)
            }
            Motion::Chaser { duration, .. } => Follower::chaser_points(template.kind, duration, value, destination),
        };
        Self { follower }
    }

    pub fn kind(&self) -> Kind {
        self.follower.kind
    }

    /// An array (or a tau or tolerance) arrives on `field`.
    pub fn receive(&mut self, field: &str, items: &[Fv], v: Value, now: f64) -> MfOut {
        let out = if matches!(field, "value" | "destination") {
            self.follower.receive_points(field, items, now)
        } else {
            self.follower.receive_param(field, v)
        };
        let out = self.follower.note(out);
        (out.value, out.active, out.echo)
    }

    /// One frame.
    pub fn tick(&mut self, now: f64) -> MfOut {
        let out = self.follower.tick_points(now);
        let out = self.follower.note(out);
        (out.value, out.active, out.echo)
    }

    pub fn values(&self) -> Vec<Fv> {
        self.follower.values.clone()
    }

    pub fn active(&self) -> bool {
        self.follower.active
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

    fn s(x: f32) -> Fv {
        Fv::Lin(Vec4::new(x, 0.0, 0.0, 0.0))
    }

    fn scalar(v: Value) -> f32 {
        match v {
            Value::Float(f) => f,
            _ => panic!("{v:?}"),
        }
    }

    fn value_of(events: &[(&str, Value)]) -> Option<Value> {
        events.iter().find(|(f, _)| *f == "value").map(|(_, v)| *v)
    }

    const FPS: f64 = 60.0;

    #[test]
    fn the_first_frame_reports_the_initial_state() {
        // 39.3.3: equal initial values send the value once; different ones start a transition.
        let mut still = Follower::damper(Kind::Scalar, 0.5, 1, 0.01, s(2.0), s(2.0), 0.0);
        assert_eq!(still.tick(0.0), [("value", Value::Float(2.0))]);
        assert!(still.tick(1.0 / FPS).is_empty());
        let mut moving = Follower::chaser(Kind::Scalar, 1.0, s(0.0), s(1.0), 0.0);
        assert_eq!(moving.tick(0.0), [("isActive", Value::Bool(true))]);
        assert!(moving.active);
    }

    #[test]
    fn a_first_order_damper_is_an_exponential() {
        let mut d = Follower::damper(Kind::Scalar, 0.5, 1, 1e-4, s(0.0), s(0.0), 0.0);
        d.tick(0.0);
        assert_eq!(d.receive("destination", Value::Float(10.0), 0.0), [("isActive", Value::Bool(true))]);
        let mut last = 0.0;
        for k in 1..=30 {
            last = scalar(value_of(&d.tick(f64::from(k) / FPS)).unwrap());
        }
        let expect = 10.0 * (1.0 - (-0.5f64 / 0.5).exp()) as f32;
        assert!((last - expect).abs() < 1e-3, "{last} vs {expect}");
    }

    #[test]
    fn a_damper_stops_exactly_on_its_destination() {
        let mut d = Follower::damper(Kind::Scalar, 0.1, 3, 1e-3, s(0.0), s(1.0), 0.0);
        let mut events = d.tick(0.0);
        for k in 1..600 {
            events = d.tick(f64::from(k) / FPS);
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
        let mut c = Follower::chaser(Kind::Scalar, 2.0, s(0.0), s(0.0), 0.0);
        c.tick(0.0);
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
        let mut c = Follower::chaser(Kind::Scalar, 1.0, s(0.0), s(0.0), 0.0);
        c.tick(0.0);
        c.receive("destination", Value::Float(1.0), 0.0);
        let a = scalar(value_of(&c.tick(0.5)).unwrap());
        c.receive("destination", Value::Float(-1.0), 0.55);
        let b = scalar(value_of(&c.tick(0.55)).unwrap());
        assert!((b - a).abs() < 0.1, "no jump when retargeted: {a} → {b}");
        let mut last = Vec::new();
        let mut t = 0.55;
        while c.active {
            t += 0.05;
            last = c.tick(t);
        }
        assert!(t <= 1.6, "done one duration after the last change");
        assert_eq!(value_of(&last), Some(Value::Float(-1.0)));
    }

    #[test]
    fn orientation_chaser_takes_the_short_way() {
        let a = Quat::from_rotation_y(0.1);
        let b = Quat::from_rotation_y(-0.1);
        let mut c = Follower::chaser(Kind::Rotation, 1.0, Fv::Rot(a), Fv::Rot(a), 0.0);
        c.tick(0.0);
        c.receive("destination", Value::Rotation(-b), 0.0); // same rotation, other hemisphere
        let Some(Value::Rotation(mid)) = value_of(&c.tick(0.5)) else { panic!() };
        assert!(mid.angle_between(Quat::IDENTITY) < 0.01, "passes through identity, not the long arc");
    }

    #[test]
    fn colour_damper_moves_in_rgb() {
        // 39.3.2's equations act on the values: half way from red to blue is (½, 0, ½).
        let mut d = Follower::damper(Kind::Color, 0.2, 1, 1e-4, Fv::Color(Vec3::X), Fv::Color(Vec3::X), 0.0);
        d.tick(0.0);
        d.receive("destination", Value::Vec3(Vec3::Z), 0.0);
        let Some(Value::Vec3(c)) = value_of(&d.tick(0.2 * std::f64::consts::LN_2)) else { panic!() };
        assert!((c - Vec3::new(0.5, 0.0, 0.5)).length() < 1e-4, "{c}");
    }

    #[test]
    fn set_value_jumps_and_goes_back_to_the_destination() {
        // 39.3.3: set_value stops the transition (isActive FALSE) and, away from the destination,
        // starts a new one back to it, whose isActive TRUE goes out at the next step.
        let mut c = Follower::chaser(Kind::Scalar, 1.0, s(0.0), s(5.0), 0.0);
        c.tick(0.0);
        assert!(c.active);
        let out = c.receive("value", Value::Float(2.0), 0.3);
        assert_eq!(out, [("value", Value::Float(2.0)), ("isActive", Value::Bool(false))]);
        let next = c.tick(0.4);
        assert!(next.contains(&("isActive", Value::Bool(true))), "{next:?}");
        // A value at the destination stops it for good.
        let out = c.receive("value", Value::Float(5.0), 0.5);
        assert!(out.contains(&("isActive", Value::Bool(false))));
        assert!(c.tick(0.6).is_empty());
    }

    #[test]
    fn tau_and_tolerance_take_effect_at_once() {
        let mut d = Follower::damper(Kind::Scalar, 0.5, 1, 0.01, s(0.0), s(0.0), 0.0);
        assert_eq!(d.receive("tau", Value::Time(0.25), 0.0), [("tau", Value::Time(0.25))]);
        assert!(matches!(d.motion, Motion::Damper { tau, .. } if tau == 0.25));
    }
}
