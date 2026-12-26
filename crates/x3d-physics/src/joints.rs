//! X3D joints on Rapier constraints: what each holds, drives and reads (19775-1 37.4).
//!
//! A joint's anchor and axes are authored in the collection's frame, for the bodies where the file puts
//! them. Each is kept in both bodies' own frames, so it rides them however they are turned. Angles and
//! separations count from that first pose, and keep counting past half a turn.

use glam::{Mat3, Quat, Vec3};
use rapier3d::prelude::*;
use x3d_scene::physics::{Drive, Joint, JointKind};
use x3d_scene::runtime::Value;

use crate::convert::{pose, to_quat, to_vec, v};

/// The position motors that hold a MotorJoint at its angles (Rapier's acceleration-based model, so
/// independent of mass): about critically damped, settling in a quarter second.
const HOLD_STIFFNESS: f32 = 200.0;
const HOLD_DAMPING: f32 = 30.0;
/// The gain of a speed motor: high enough that only its torque limits it.
const SPEED_GAIN: f32 = 1e6;
/// Rapier measures an angle limit within half a turn of the joint's frames.
const WIDEST: f32 = 3.1;
/// The slowest arrival at a stop that bounces, rad/s or m/s.
const SLOWEST_BOUNCE: f32 = 0.05;

/// The most solver steps a bounce takes.
const LONGEST_BOUNCE: u32 = 8;

/// A force and torque on a body, in the collection's frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Push {
    pub force: Vec3,
    pub torque: Vec3,
}

/// One axis as each body carries it.
#[derive(Debug, Clone, Copy, Default)]
struct Axis {
    in1: Vec3,
    in2: Vec3,
}

/// A joint in the simulation.
#[derive(Debug)]
pub(crate) struct JointState {
    pub handle: ImpulseJointHandle,
    /// Indexes into the collection's bodies; `None` is the world.
    ends: [Option<usize>; 2],
    bodies: [RigidBodyHandle; 2],
    /// The anchor in each body's frame.
    anchors: [Vec3; 2],
    axes: [Axis; 3],
    /// Square to the first axis: a hinge's angle is the turn between its two copies.
    side: Axis,
    /// The angle between a two-axis joint's axes as authored.
    spread: f32,
    /// Angle (or separation) and rate by axis.
    position: [f32; 3],
    rate: [f32; 3],
    /// The rate about the first axis one step before the last: a stop may take two steps to halt a body.
    earlier: f32,
    /// The rate to leave a stop with, and the steps left to reach it.
    bounce: Option<(f32, u32)>,
    /// A MotorJoint loaded with angles and no torque: it turns its bodies to the angles.
    holds: bool,
    /// The constraint must be written again.
    pub dirty: bool,
}

struct Frame {
    at: Vec3,
    turn: Quat,
}

fn frame(b: &RigidBody) -> Frame {
    Frame { at: to_vec(b.translation()), turn: to_quat(b.rotation()) }
}

/// The turn about `axis` (a unit vector) that takes `from` to `to`, both square to it.
fn turn_about(axis: Vec3, from: Vec3, to: Vec3) -> f32 {
    axis.dot(from.cross(to)).atan2(from.dot(to))
}

/// `angle` plus the whole turns that bring it nearest `last`.
fn unwrap(angle: f32, last: f32) -> f32 {
    use std::f32::consts::TAU;
    angle + TAU * ((last - angle) / TAU).round()
}

/// Axes 1 to 3 of a joint in the collection's frame; one it lacks is zero.
fn authored_axes(kind: &JointKind) -> [Vec3; 3] {
    match *kind {
        JointKind::Ball => [Vec3::ZERO; 3],
        JointKind::Hinge { axis, .. } | JointKind::Slider { axis, .. } => [axis, Vec3::ZERO, Vec3::ZERO],
        JointKind::TwoAxis { axis1, axis2, .. } => [axis1, axis2, Vec3::ZERO],
        JointKind::Motor { axes, .. } => axes.map(|a| a.map_or(Vec3::ZERO, |a| a.axis)),
    }
}

impl JointState {
    /// Join `bodies`, which must be where the file puts them.
    pub fn new(
        joint: &Joint,
        ends: [Option<usize>; 2],
        bodies: [RigidBodyHandle; 2],
        set: &RigidBodySet,
        joints: &mut ImpulseJointSet,
    ) -> Self {
        let frames = bodies.map(|h| frame(&set[h]));
        let carried = |a: Vec3| Axis { in1: frames[0].turn.inverse() * a, in2: frames[1].turn.inverse() * a };
        let axes = authored_axes(&joint.kind);
        // A slider has no anchor of its own: it pulls and pushes through body2's centre.
        let anchor = match (joint.kind, ends) {
            (JointKind::Slider { .. }, [_, Some(_)]) => to_vec(set[bodies[1]].center_of_mass()),
            (JointKind::Slider { .. }, _) => to_vec(set[bodies[0]].center_of_mass()),
            _ => joint.anchor,
        };
        let side = if axes[0] == Vec3::ZERO { Vec3::ZERO } else { axes[0].normalize().any_orthonormal_vector() };
        let holds = match joint.kind {
            JointKind::Motor { axes, auto_calc: false } => {
                let mut motors = axes.iter().flatten();
                motors.clone().all(|m| m.torque == 0.0) && motors.any(|m| m.angle != 0.0)
            }
            _ => false,
        };
        let mut state = Self {
            handle: ImpulseJointHandle::invalid(),
            ends,
            bodies,
            anchors: [0, 1].map(|i: usize| frames[i].turn.inverse() * (anchor - frames[i].at)),
            axes: axes.map(carried),
            side: carried(side),
            spread: axes[0].angle_between(axes[1]),
            position: [0.0; 3],
            rate: [0.0; 3],
            earlier: 0.0,
            bounce: None,
            holds,
            dirty: false,
        };
        state.handle = joints.insert(bodies[0], bodies[1], state.constraint(joint, set), true);
        state.read(joint, set, 0.0);
        state
    }

    /// The axes where they point now: axis 1 rides body1 and axis 2 body2, except in a MotorJoint, whose
    /// axis 1 is fixed in the collection's frame, axis 2 rides body1 and axis 3 body2 (37.4.9).
    fn axes_now(&self, kind: &JointKind, f1: &Frame, f2: &Frame) -> [Vec3; 3] {
        let [a, b, c] = self.axes;
        match kind {
            JointKind::Motor { axes, .. } => [axes[0].map_or(Vec3::ZERO, |a| a.axis), f1.turn * b.in1, f2.turn * c.in2],
            _ => [f1.turn * a.in1, f2.turn * b.in2, Vec3::ZERO],
        }
    }

    /// The Rapier constraint for the joint as its fields and its bodies are now.
    fn constraint(&self, joint: &Joint, set: &RigidBodySet) -> GenericJoint {
        let (f1, f2) = (frame(&set[self.bodies[0]]), frame(&set[self.bodies[1]]));
        // A constraint whose axes are the columns of `b1` and `b2`, turned with each body.
        let build = |locked: JointAxesMask, b1: Quat, b2: Quat| {
            let mut g = GenericJoint::new(locked);
            g.local_frame1 = pose(self.anchors[0], b1);
            g.local_frame2 = pose(self.anchors[1], b2);
            g
        };
        let basis = |x: Vec3, y: Vec3| Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y)));
        // A stop that does not correct leaves a body already past it where it is.
        let limits = |min: f32, max: f32, at: f32| {
            if joint.stop_corrects { [min, max] } else { [min.min(at), max.max(at)] }
        };
        let full_turn = |min: f32, max: f32| max - min > std::f32::consts::TAU - 1e-3;
        // Leaving a stop, a motor sets the rate in place of the stop.
        let leave = |g: &mut GenericJoint, axis: JointAxis| {
            if let Some((rate, _)) = self.bounce {
                g.limit_axes = JointAxesMask::empty();
                g.set_motor_velocity(axis, rate, SPEED_GAIN);
            }
        };
        let ([a, ..], s) = (self.axes, self.side);
        let along = |g: Axis| (basis(g.in1, s.in1), basis(g.in2, s.in2));
        match joint.kind {
            JointKind::Ball => build(JointAxesMask::LIN_AXES, Quat::IDENTITY, Quat::IDENTITY),
            JointKind::Hinge { min, max, .. } => {
                let (b1, b2) = along(a);
                let mut g = build(JointAxesMask::LOCKED_REVOLUTE_AXES, b1, b2);
                if min <= max && !full_turn(min, max) {
                    g.set_limits(JointAxis::AngX, limits(min, max, self.position[0]));
                }
                leave(&mut g, JointAxis::AngX);
                g
            }
            JointKind::Slider { min, max, .. } => {
                let (b1, b2) = along(a);
                let mut g = build(JointAxesMask::LOCKED_PRISMATIC_AXES, b1, b2);
                if min <= max {
                    g.set_limits(JointAxis::LinX, limits(min, max, self.position[0]));
                }
                leave(&mut g, JointAxis::LinX);
                g
            }
            // The one turn it forbids is about the normal of its two axes, which moves with both bodies: so
            // the frames are set anew at every step. They share that normal as Z, and part about it by as
            // much as the axes have left the angle they were authored at.
            JointKind::TwoAxis { min1, max1, drives, .. } => {
                let [x, y, _] = self.axes_now(&joint.kind, &f1, &f2);
                let z = x.cross(y).normalize_or(x.any_orthonormal_vector());
                let x2 = Quat::from_axis_angle(z, -self.spread) * y;
                let mut g = build(
                    JointAxesMask::LIN_AXES | JointAxesMask::ANG_Z,
                    f1.turn.inverse() * basis(x, z.cross(x)),
                    f2.turn.inverse() * basis(x2, z.cross(x2)),
                );
                if min1 <= max1 && !full_turn(min1, max1) {
                    let at = self.position[0];
                    let [lo, hi] = limits(min1, max1, at);
                    g.set_limits(JointAxis::AngX, [(lo - at).max(-WIDEST), (hi - at).min(WIDEST)]);
                }
                let drives = drives.into_iter().flatten();
                for (axis, Drive { speed, max_torque }) in [JointAxis::AngX, JointAxis::AngY].into_iter().zip(drives) {
                    if max_torque > 0.0 {
                        g.set_motor_velocity(axis, speed, SPEED_GAIN);
                        g.set_motor_max_force(axis, max_torque);
                    }
                }
                if self.bounce.is_some() {
                    leave(&mut g, JointAxis::AngX);
                    g.set_motor_max_force(JointAxis::AngX, f32::MAX);
                }
                g
            }
            // It holds nothing in place. Given angles and no torque, it turns to them, in a frame whose
            // X, Y and Z are the motor axes (made square when they are not).
            JointKind::Motor { axes, .. } => {
                let mut g = GenericJoint::default();
                if self.holds {
                    let [one, two, _] = self.axes;
                    let square = |first: Vec3, second: Vec3| {
                        let x = first.normalize_or(Vec3::X);
                        let y = (second - x * second.dot(x)).normalize_or(x.any_orthonormal_vector());
                        basis(x, y)
                    };
                    g = build(JointAxesMask::empty(), square(one.in1, two.in1), square(one.in2, two.in2));
                    for (axis, m) in [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ].into_iter().zip(axes) {
                        if let Some(m) = m {
                            g.set_motor_position(axis, m.angle, HOLD_STIFFNESS, HOLD_DAMPING);
                        }
                    }
                }
                g
            }
        }
    }

    /// Before a step: write the constraint again if it changed.
    pub fn prepare(&mut self, joint: &Joint, set: &RigidBodySet, joints: &mut ImpulseJointSet) {
        let follows = matches!(joint.kind, JointKind::TwoAxis { .. });
        if !(self.dirty || follows) {
            return;
        }
        let mut fresh = self.constraint(joint, set);
        if let Some(old) = joints.get_mut(self.handle, false) {
            // Keep the solver's running impulses, so it starts warm.
            let warm = if self.bounce.is_some() { 0 } else { fresh.limits.len() };
            for i in 0..warm {
                fresh.limits[i].impulse = old.data.limits[i].impulse;
                fresh.motors[i].impulse = old.data.motors[i].impulse;
            }
            old.data = fresh;
        }
        self.dirty = false;
    }

    /// The forces the joint itself puts on its bodies: a slider's push and a motor's torques.
    pub fn push(&self, joint: &Joint, set: &RigidBodySet, pushes: &mut [Push]) {
        let (f1, f2) = (frame(&set[self.bodies[0]]), frame(&set[self.bodies[1]]));
        let axes = self.axes_now(&joint.kind, &f1, &f2);
        let mut add = |end: usize, force: Vec3, torque: Vec3| {
            if let Some(p) = self.ends[end].and_then(|i| pushes.get_mut(i)) {
                p.force += force;
                p.torque += torque;
            }
        };
        match joint.kind {
            JointKind::Slider { force, .. } if force != 0.0 => {
                let push = axes[0] * force;
                let at = f2.at + f2.turn * self.anchors[1];
                for (end, push) in [(0, -push), (1, push)] {
                    let arm = at - to_vec(set[self.bodies[end]].center_of_mass());
                    add(end, push, arm.cross(push));
                }
            }
            JointKind::Motor { axes: motors, .. } => {
                let torque: Vec3 = motors.iter().zip(axes).filter_map(|(m, a)| m.map(|m| a * m.torque)).sum();
                add(0, Vec3::ZERO, -torque);
                add(1, Vec3::ZERO, torque);
            }
            _ => {}
        }
    }

    /// Read the angles, separations and rates, `dt` after the last reading.
    fn read(&mut self, joint: &Joint, set: &RigidBodySet, dt: f32) {
        let (b1, b2) = (&set[self.bodies[0]], &set[self.bodies[1]]);
        let (f1, f2) = (frame(b1), frame(b2));
        let spin = to_vec(b2.angvel()) - to_vec(b1.angvel());
        let [x, y, z] = self.axes_now(&joint.kind, &f1, &f2);
        match joint.kind {
            JointKind::Ball => {}
            JointKind::Hinge { .. } => {
                let turn = turn_about(x, f1.turn * self.side.in1, f2.turn * self.side.in2);
                self.position[0] = unwrap(turn, self.position[0]);
                self.rate[0] = spin.dot(x);
            }
            JointKind::Slider { .. } => {
                let (at1, at2) = (f1.at + f1.turn * self.anchors[0], f2.at + f2.turn * self.anchors[1]);
                self.position[0] = (at2 - at1).dot(x);
                let speed = |b: &RigidBody| to_vec(b.velocity_at_point(v(at2)));
                self.rate[0] = (speed(b2) - speed(b1)).dot(x);
            }
            JointKind::TwoAxis { .. } => {
                // Axis 2 shows the turn about axis 1, against where body1 carries it, and the other way round.
                let across = |axis: Vec3, a: Vec3| a - axis * a.dot(axis);
                let first = turn_about(x, across(x, f1.turn * self.axes[1].in1), across(x, y));
                let second = turn_about(y, across(y, x), across(y, f2.turn * self.axes[0].in2));
                self.position[0] = unwrap(first, self.position[0]);
                self.position[1] = unwrap(second, self.position[1]);
                // spin = rate1 x + rate2 y, whether or not x and y are square.
                let c = x.dot(y);
                let det = (1.0 - c * c).max(1e-6);
                let (sx, sy) = (spin.dot(x), spin.dot(y));
                self.rate[0] = (sx - c * sy) / det;
                self.rate[1] = (sy - c * sx) / det;
            }
            JointKind::Motor { axes, auto_calc } => {
                for (i, axis) in [x, y, z].into_iter().enumerate() {
                    self.rate[i] = spin.dot(axis);
                    self.position[i] = match axes[i] {
                        Some(m) if !auto_calc => m.angle,
                        _ => self.position[i] + self.rate[i] * dt,
                    };
                }
            }
        }
    }

    /// After a step: read the joint, and see whether it met a stop that bounces.
    pub fn finish(&mut self, joint: &Joint, set: &RigidBodySet, dt: f32) {
        let last = self.rate[0];
        let came = if self.earlier * last > 0.0 && self.earlier.abs() > last.abs() { self.earlier } else { last };
        self.earlier = last;
        self.read(joint, set, dt);
        if let Some((rate, steps)) = self.bounce {
            // A heavy body on a long lever takes the solver a few steps to turn round.
            let reached = (self.rate[0] - rate).abs() < 0.01 * rate.abs();
            self.bounce = if reached || steps == 0 { None } else { Some((rate, steps - 1)) };
            self.dirty = true;
            return;
        }
        let (min, max) = match joint.kind {
            JointKind::Hinge { min, max, .. } | JointKind::Slider { min, max, .. } => (min, max),
            JointKind::TwoAxis { min1, max1, .. } => (min1, max1),
            _ => return,
        };
        if joint.stop_bounce <= 0.0 || min > max || came.abs() < SLOWEST_BOUNCE {
            return;
        }
        let stop = if came > 0.0 { max } else { min };
        let near = (stop - self.position[0]) * came.signum() < 1.5 * came.abs() * dt;
        let slowed = self.rate[0] * came.signum() < 0.9 * came.abs();
        if near && slowed {
            self.earlier = 0.0;
            self.bounce = Some((-came * joint.stop_bounce, LONGEST_BOUNCE));
            self.dirty = true;
        }
    }

    /// The joint's outputs that `forceOutput` selects, as they read now.
    pub fn readings(&self, joint: &Joint) -> Vec<(&'static str, Value)> {
        let mut out = Vec::new();
        let anchors = [("body1AnchorPoint", self.anchors[0]), ("body2AnchorPoint", self.anchors[1])];
        let scalars = |names: &[[&'static str; 2]]| {
            let read = |(i, [p, r]): (usize, &[&'static str; 2])| {
                [(*p, Value::Float(self.position[i])), (*r, Value::Float(self.rate[i]))]
            };
            names.iter().enumerate().flat_map(read).collect::<Vec<_>>()
        };
        let vectors = |v: &[(&'static str, Vec3)]| v.iter().map(|(n, a)| (*n, Value::Vec3(*a))).collect::<Vec<_>>();
        match joint.kind {
            JointKind::Ball => out.extend(vectors(&anchors)),
            JointKind::Hinge { .. } => {
                out.extend(vectors(&anchors));
                out.extend(scalars(&[["angle", "angleRate"]]));
            }
            JointKind::Slider { .. } => out.extend(scalars(&[["separation", "separationRate"]])),
            JointKind::TwoAxis { drives, .. } => {
                out.extend(vectors(&anchors));
                out.extend(vectors(&[("body1Axis", self.axes[0].in1), ("body2Axis", self.axes[1].in2)]));
                if drives.is_some() {
                    out.extend(scalars(&[["hinge1Angle", "hinge1AngleRate"], ["hinge2Angle", "hinge2AngleRate"]]));
                }
            }
            JointKind::Motor { .. } => out.extend(scalars(&[
                ["motor1Angle", "motor1AngleRate"],
                ["motor2Angle", "motor2AngleRate"],
                ["motor3Angle", "motor3AngleRate"],
            ])),
        }
        out.retain(|(name, _)| joint.sends(name));
        out
    }
}
