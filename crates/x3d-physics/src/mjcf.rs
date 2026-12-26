//! A RigidBodyCollection as a [MuJoCo](https://mujoco.org) model (MJCF), so that a second engine can run it.
//!
//! MuJoCo, MuJoCo Warp and NVIDIA's Newton all read this file. Joined bodies become a kinematic tree, so the
//! joints hold exactly there, where Rapier solves them as constraints: that difference is what makes the two
//! worth comparing. The keyframe `start` holds the authored velocities and the joint motors' settings.
//!
//! MJCF has no place for a constant force on a body: each body's `forces`, `torques` and damping are
//! written as `custom` numbers (`push:NAME`, `damp:NAME`) for the caller to apply. A MotorJoint,
//! and a joint that would close a loop, are left out with a comment.

use std::fmt::Write as _;

use glam::{Mat3, Quat, Vec3};
use x3d_scene::physics::{Body, BodyCollection, Collider, ColliderShape, Joint, JointKind};

use crate::mass;

/// Sides of the mesh that stands for a Cone, which MuJoCo lacks.
const CONE_SIDES: u32 = 32;
/// A velocity motor's gain, N·m per rad/s: stiff, so that its torque limit decides.
const MOTOR_GAIN: f32 = 1e3;

/// How fast a contact pushes back, seconds.
const CONTACT_TIME: f32 = 0.004;

struct Writer<'a> {
    c: &'a BodyCollection,
    names: Vec<String>,
    /// The joint that hangs each body in the tree, and the body it hangs from.
    hung: Vec<Option<(usize, Option<usize>)>>,
    assets: String,
    tree: String,
    actuators: String,
    custom: String,
    qpos: Vec<f32>,
    qvel: Vec<f32>,
    ctrl: Vec<f32>,
}

fn nums(values: &[f32]) -> String {
    values.iter().map(f32::to_string).collect::<Vec<_>>().join(" ")
}

fn vec3(a: Vec3) -> String {
    nums(&a.to_array())
}

/// MuJoCo writes a quaternion w first.
fn quat(q: Quat) -> String {
    nums(&[q.w, q.x, q.y, q.z])
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('"', "&quot;")
}

/// The collection as an MJCF document.
pub fn mjcf(c: &BodyCollection) -> String {
    let name = |(i, b): (usize, &Body)| b.def.as_deref().map_or_else(|| format!("body{i}"), escape);
    let mut w = Writer {
        c,
        names: c.bodies.iter().enumerate().map(name).collect(),
        hung: vec![None; c.bodies.len()],
        assets: String::new(),
        tree: String::new(),
        actuators: String::new(),
        custom: String::new(),
        qpos: Vec::new(),
        qvel: Vec::new(),
        ctrl: Vec::new(),
    };
    let left_out = w.hang();
    for i in 0..c.bodies.len() {
        if !matches!(w.hung[i], Some((_, Some(_)))) {
            w.body(i, None, 2);
        }
    }
    let mut out = format!("<mujoco model=\"{}\">\n", escape(c.def.as_deref().unwrap_or("collection")));
    for note in left_out {
        let _ = writeln!(out, "  <!-- {note} -->");
    }
    let _ = write!(
        out,
        "  <compiler angle=\"radian\" autolimits=\"true\"/>\n  \
         <option gravity=\"{}\" timestep=\"0.001\" integrator=\"implicitfast\"/>\n",
        vec3(c.gravity)
    );
    for (tag, content) in
        [("custom", &w.custom), ("asset", &w.assets), ("worldbody", &w.tree), ("actuator", &w.actuators)]
    {
        if !content.is_empty() {
            let _ = write!(out, "  <{tag}>\n{content}  </{tag}>\n");
        }
    }
    let _ = write!(
        out,
        "  <keyframe>\n    <key name=\"start\" qpos=\"{}\" qvel=\"{}\" ctrl=\"{}\"/>\n  </keyframe>\n</mujoco>\n",
        nums(&w.qpos),
        nums(&w.qvel),
        nums(&w.ctrl)
    );
    out
}

impl Writer<'_> {
    /// Choose the joints that make the tree; say which are left out.
    fn hang(&mut self) -> Vec<String> {
        let mut left_out = Vec::new();
        for (j, joint) in self.c.joints.iter().enumerate() {
            let name = joint.def.as_deref().unwrap_or("a joint").replace("--", "- -");
            if matches!(joint.kind, JointKind::Motor { .. }) {
                left_out.push(format!("{name}: MJCF has no MotorJoint"));
                continue;
            }
            // Hang the second body from the first, or the first from a second that is fixed or the world.
            let free = |i: Option<usize>| i.filter(|&i| !self.c.bodies[i].fixed && self.hung[i].is_none());
            let ends = [(joint.body2, joint.body1), (joint.body1, joint.body2)];
            let hang = ends.into_iter().find_map(|(child, parent)| {
                let child = free(child)?;
                // Walk up from the parent: meeting the child would close a loop.
                let mut above = parent;
                while let Some(p) = above {
                    if p == child {
                        return None;
                    }
                    above = self.hung[p].and_then(|(_, parent)| parent);
                }
                Some((child, parent))
            });
            match hang {
                Some((child, parent)) => self.hung[child] = Some((j, parent)),
                None if joint.body1.or(joint.body2).is_some() => left_out.push(format!("{name}: it closes a loop")),
                None => {}
            }
        }
        left_out
    }

    fn body(&mut self, i: usize, parent: Option<usize>, depth: usize) {
        let c = self.c;
        let b = &c.bodies[i];
        if !b.enabled {
            return;
        }
        let pad = "  ".repeat(depth);
        let (at, turn) = match parent.map(|p| &c.bodies[p]) {
            Some(p) => {
                let back = p.orientation.inverse();
                (back * (b.position - p.position), back * b.orientation)
            }
            None => (b.position, b.orientation),
        };
        let name = self.names[i].clone();
        let weightless = if b.use_gravity { "" } else { " gravcomp=\"1\"" };
        let _ =
            writeln!(self.tree, "{pad}<body name=\"{name}\" pos=\"{}\" quat=\"{}\"{weightless}>", vec3(at), quat(turn));
        if !b.fixed {
            match self.hung[i] {
                Some((j, parent)) => self.joint(&c.joints[j], j, i, parent, &pad),
                None => self.free(b, &pad),
            }
            self.inertial(b, &pad);
            self.extras(b, &name);
        }
        for (k, col) in b.colliders.iter().enumerate() {
            self.geom(col, &format!("{name}:{k}"), &pad);
        }
        for child in 0..c.bodies.len() {
            if self.hung[child].is_some_and(|(_, parent)| parent == Some(i)) {
                self.body(child, Some(i), depth + 1);
            }
        }
        let _ = writeln!(self.tree, "{pad}</body>");
    }

    fn free(&mut self, b: &Body, pad: &str) {
        let _ = writeln!(self.tree, "{pad}  <freejoint/>");
        let q = b.orientation;
        self.qpos.extend(b.position.to_array());
        self.qpos.extend([q.w, q.x, q.y, q.z]);
        // MuJoCo moves the body's origin, X3D its centre of mass.
        let arm = q * b.center_of_mass;
        self.qvel.extend((b.linear_velocity - b.angular_velocity.cross(arm)).to_array());
        self.qvel.extend((q.inverse() * b.angular_velocity).to_array());
    }

    /// The joint between body `i` and its parent, in body `i`'s frame.
    fn joint(&mut self, joint: &Joint, j: usize, i: usize, parent: Option<usize>, pad: &str) {
        let b = &self.c.bodies[i];
        let still = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
        let (p_at, p_speed, p_spin) = parent.map_or(still, |p| {
            let p = &self.c.bodies[p];
            (p.position, p.linear_velocity, p.angular_velocity)
        });
        let spin = b.angular_velocity - p_spin;
        let back = b.orientation.inverse();
        // Positive is always body2 against body1, whichever of them hangs.
        let sense = if joint.body2 == Some(i) { 1.0 } else { -1.0 };
        let name = joint.def.as_deref().map_or_else(|| format!("joint{j}"), escape);
        let pos = vec3(back * (joint.anchor - b.position));
        let mut write = |kind: &str, name: &str, axis: Vec3, limits: Option<[f32; 2]>| {
            let range = limits.map_or_else(String::new, |[lo, hi]| format!(" range=\"{lo} {hi}\""));
            let axis = if kind == "ball" { String::new() } else { format!(" axis=\"{}\"", vec3(back * axis * sense)) };
            let _ = writeln!(self.tree, "{pad}  <joint name=\"{name}\" type=\"{kind}\" pos=\"{pos}\"{axis}{range}/>");
        };
        let turns = |lo: f32, hi: f32| (lo <= hi && hi - lo < std::f32::consts::TAU - 1e-3).then_some([lo, hi]);
        match joint.kind {
            JointKind::Ball => {
                write("ball", &name, Vec3::ZERO, None);
                self.qpos.extend([1.0, 0.0, 0.0, 0.0]);
                self.qvel.extend((back * spin).to_array());
            }
            JointKind::Hinge { axis, min, max } => {
                write("hinge", &name, axis, turns(min, max));
                self.qpos.push(0.0);
                self.qvel.push(spin.dot(axis) * sense);
            }
            JointKind::Slider { axis, min, max, force } => {
                write("slide", &name, axis, (min <= max).then_some([min, max]));
                self.qpos.push(0.0);
                let carried = p_speed + p_spin.cross(b.position - p_at);
                self.qvel.push((b.linear_velocity - carried).dot(axis) * sense);
                if force != 0.0 {
                    let _ = writeln!(self.actuators, "    <motor name=\"{name}:force\" joint=\"{name}\"/>");
                    self.ctrl.push(force);
                }
            }
            JointKind::TwoAxis { axis1, axis2, min1, max1, drives } => {
                // MuJoCo turns the first joint about an axis of the parent, the last about one of the child.
                let mut axes = [(1, axis1, turns(min1, max1)), (2, axis2, None)];
                if sense < 0.0 {
                    axes.reverse();
                }
                for (n, axis, limits) in axes {
                    write("hinge", &format!("{name}:{n}"), axis, limits);
                    self.qpos.push(0.0);
                    self.qvel.push(spin.dot(axis) * sense);
                }
                for (n, d) in drives.into_iter().flatten().enumerate().filter(|(_, d)| d.max_torque > 0.0) {
                    let _ = writeln!(
                        self.actuators,
                        "    <velocity name=\"{name}:{0}\" joint=\"{name}:{0}\" kv=\"{MOTOR_GAIN}\" \
                         forcerange=\"-{1} {1}\"/>",
                        n + 1,
                        d.max_torque
                    );
                    self.ctrl.push(d.speed);
                }
            }
            JointKind::Motor { .. } => {}
        }
    }

    fn inertial(&mut self, b: &Body, pad: &str) {
        let i: Mat3 = mass::inertia(b);
        let full = [i.x_axis.x, i.y_axis.y, i.z_axis.z, i.x_axis.y, i.x_axis.z, i.y_axis.z];
        let _ = writeln!(
            self.tree,
            "{pad}  <inertial pos=\"{}\" mass=\"{}\" fullinertia=\"{}\"/>",
            vec3(b.center_of_mass),
            b.mass,
            nums(&full)
        );
    }

    /// What MJCF cannot say of a body: its constant push and its damping.
    fn extras(&mut self, b: &Body, name: &str) {
        let (force, torque): (Vec3, Vec3) = (b.forces.iter().sum(), b.torques.iter().sum());
        if force != Vec3::ZERO || torque != Vec3::ZERO {
            let data = format!("{} {}", vec3(force), vec3(torque));
            let _ = writeln!(self.custom, "    <numeric name=\"push:{name}\" data=\"{data}\"/>");
        }
        if b.auto_damp {
            let data = nums(&[b.linear_damping, b.angular_damping]);
            let _ = writeln!(self.custom, "    <numeric name=\"damp:{name}\" data=\"{data}\"/>");
        }
    }

    fn geom(&mut self, col: &Collider, name: &str, pad: &str) {
        let filter = self.c.collider.as_ref();
        let touches = filter.is_none_or(|f| f.enabled && col.collidable.iter().any(|id| f.members.contains(id)));
        let friction = filter.and_then(|f| f.friction).unwrap_or(crate::world::FRICTION);
        // MuJoCo's cylinder lies along Z, X3D's along Y.
        let along_y = col.rotation * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        let (shape, turn) = match col.shape {
            ColliderShape::Box { size } => (format!("type=\"box\" size=\"{}\"", vec3(size * 0.5)), col.rotation),
            ColliderShape::Sphere { radius } => (format!("type=\"sphere\" size=\"{radius}\""), col.rotation),
            ColliderShape::Cylinder { radius, height } => {
                (format!("type=\"cylinder\" size=\"{radius} {}\"", height * 0.5), along_y)
            }
            ColliderShape::Cone { radius, height } => {
                let rim = (0..CONE_SIDES).flat_map(|k| {
                    let (s, c) = (k as f32 / CONE_SIDES as f32 * std::f32::consts::TAU).sin_cos();
                    [radius * c, -height / 2.0, radius * s]
                });
                let vertices: Vec<f32> = rim.chain([0.0, height / 2.0, 0.0]).collect();
                let _ = writeln!(self.assets, "    <mesh name=\"{name}\" vertex=\"{}\"/>", nums(&vertices));
                (format!("type=\"mesh\" mesh=\"{name}\""), col.rotation)
            }
        };
        // A contact is a stiff spring in MuJoCo; its damping ratio gives the bounce.
        let ln = filter.map_or(0.0, |f| f.bounce).clamp(1e-3, 1.0).ln();
        let damping = -ln / (ln * ln + std::f32::consts::PI.powi(2)).sqrt();
        let contact = if touches { "" } else { " contype=\"0\" conaffinity=\"0\"" };
        let _ = writeln!(
            self.tree,
            "{pad}  <geom name=\"{name}\" {shape} pos=\"{}\" quat=\"{}\" mass=\"0\" friction=\"{friction}\" \
             solref=\"{CONTACT_TIME} {damping}\"{contact}/>",
            vec3(col.translation),
            quat(turn)
        );
    }
}
