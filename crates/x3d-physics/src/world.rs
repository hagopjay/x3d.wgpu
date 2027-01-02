//! One RigidBodyCollection as a Rapier world.

use glam::{DMat3, DVec3, Mat3, Vec3};
use rapier3d::prelude::*;
use x3d_scene::physics::{Body, BodyCollection, Collider as Collidable, ColliderShape, Contact};
use x3d_scene::physics::{Input, Joint, JointKind, Motion, Part};
use x3d_scene::runtime::Value;

use crate::convert::{pose, q, to_quat, to_vec, v};
use crate::joints::{JointState, Push};
use crate::{DT, MAX_CONTACTS, SUBSTEPS, mass};

/// How far apart two collidables may be and still touch (metres).
const TOUCHING: f32 = 0.01;
/// Friction where the file sets none.
pub(crate) const FRICTION: f32 = 0.6;
/// One solver step, seconds.
const H: f32 = (DT / SUBSTEPS as f64) as f32;

pub(crate) struct World {
    /// The collection as its fields stand now: what the file says, and the events since.
    model: BodyCollection,
    params: IntegrationParameters,
    pipeline: PhysicsPipeline,
    islands: IslandManager,
    broad: DefaultBroadPhase,
    narrow: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    constraints: ImpulseJointSet,
    multibody: MultibodyJointSet,
    soft: SoftBodySet,
    ccd: CCDSolver,
    /// By body of the collection.
    handles: Vec<RigidBodyHandle>,
    /// By body: inertia about the centre of mass, in its own axes.
    inertias: Vec<Mat3>,
    /// By body: the force and torque it is under, as Rapier has them.
    pushes: Vec<Push>,
    /// By body: how long it has been slow enough to be disabled (`autoDisable`), seconds.
    quiet: Vec<f32>,
    /// By joint of the collection.
    joints: Vec<JointState>,
    /// A CollisionSensor watches it: gather `contacts` after each step.
    pub watched: bool,
    pub contacts: Vec<Contact>,
}

/// Rapier's mass properties of a body: its mass and inertia at its `centerOfMass`.
fn mass_properties(b: &Body, inertia: Mat3) -> MassProperties {
    let inertia = rapier3d::math::Matrix::from_cols_array(&inertia.to_cols_array());
    MassProperties::with_inertia_matrix(v(b.center_of_mass), b.mass, inertia)
}

fn rigid_body(b: &Body, inertia: Mat3, joined: bool) -> RigidBody {
    let builder = if b.fixed { RigidBodyBuilder::fixed() } else { RigidBodyBuilder::dynamic() };
    builder
        .pose(pose(b.position, b.orientation))
        .linvel(v(b.linear_velocity))
        .angvel(v(b.angular_velocity))
        .additional_mass_properties(mass_properties(b, inertia))
        .gyroscopic_forces_enabled(joined) // `World::spin` turns the others
        .gravity_scale(f32::from(u8::from(b.use_gravity)))
        .can_sleep(false) // `World::rest` puts it to sleep
        .enabled(b.enabled)
        .build()
}

/// Whether the simulation moves this body now.
fn moves(b: &RigidBody) -> bool {
    b.is_dynamic() && b.is_enabled() && !b.is_sleeping()
}

/// The spin (in the body's axes) of a body left to itself for `dt`: Euler's equations, one Runge-Kutta step.
/// A body whose three moments are equal keeps its spin.
fn free_spin(inertia: Mat3, w: Vec3, dt: f32) -> Vec3 {
    let (i, w, dt) = (inertia.as_dmat3(), w.as_dvec3(), f64::from(dt));
    if w == DVec3::ZERO || i == DMat3::from_diagonal(DVec3::splat(i.x_axis.x)) {
        return w.as_vec3();
    }
    let inverse = i.inverse();
    let rate = |w: DVec3| inverse * (i * w).cross(w);
    let a = rate(w);
    let b = rate(w + a * (dt / 2.0));
    let c = rate(w + b * (dt / 2.0));
    let d = rate(w + c * dt);
    (w + (a + 2.0 * (b + c) + d) * (dt / 6.0)).as_vec3()
}

impl World {
    pub fn new(c: &BodyCollection) -> Self {
        let mut params = IntegrationParameters { dt: H, ..IntegrationParameters::default() };
        // `iterations` are shared out over the solver steps.
        params.num_solver_iterations = (c.iterations.div_ceil(SUBSTEPS) as usize).clamp(1, 64);
        if let Some(speed) = c.max_correction_speed {
            params.normalized_max_corrective_velocity = speed;
        }
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut handles = Vec::new();
        // The collider: who touches whom, with what bounce and friction (without one: everyone, the defaults).
        let filter = c.collider.as_ref();
        let friction = filter.and_then(|f| f.friction).unwrap_or(FRICTION);
        let restitution = filter.map_or(0.0, |f| f.bounce);
        let touches = |col: &Collidable| {
            filter.is_none_or(|f| f.enabled && col.collidable.iter().any(|id| f.members.contains(id)))
        };
        let joined = |i: usize| c.joints.iter().any(|j| j.body1 == Some(i) || j.body2 == Some(i));
        let inertias: Vec<Mat3> = c.bodies.iter().map(mass::inertia).collect();
        for (bi, (b, inertia)) in c.bodies.iter().zip(&inertias).enumerate() {
            let h = bodies.insert(rigid_body(b, *inertia, joined(bi)));
            for col in &b.colliders {
                let shape = match col.shape {
                    ColliderShape::Box { size } => ColliderBuilder::cuboid(size.x * 0.5, size.y * 0.5, size.z * 0.5),
                    ColliderShape::Sphere { radius } => ColliderBuilder::ball(radius),
                    ColliderShape::Cylinder { radius, height } => ColliderBuilder::cylinder(height * 0.5, radius),
                    ColliderShape::Cone { radius, height } => ColliderBuilder::cone(height * 0.5, radius),
                };
                let groups = if touches(col) { InteractionGroups::all() } else { InteractionGroups::none() };
                // The body has the mass; its collidables only touch.
                let collider = shape
                    .position(pose(col.translation, col.rotation))
                    .density(0.0)
                    .friction(friction)
                    .restitution(restitution)
                    .collision_groups(groups)
                    .user_data(((bi as u128) << 32) | u128::from(col.collidable[0]))
                    .build();
                colliders.insert_with_parent(collider, h, &mut bodies);
            }
            handles.push(h);
        }
        for &h in &handles {
            if let Some(b) = bodies.get_mut(h) {
                b.recompute_mass_properties_from_colliders(&colliders);
            }
        }
        let mut constraints = ImpulseJointSet::new();
        let mut world_anchor = None;
        let mut joints = Vec::new();
        for j in &c.joints {
            let ends = [j.body1, j.body2];
            let joined = ends.map(|end| match end {
                Some(i) => handles[i],
                None => *world_anchor.get_or_insert_with(|| bodies.insert(RigidBodyBuilder::fixed().build())),
            });
            joints.push(JointState::new(j, ends, joined, &bodies, &mut constraints));
        }
        Self {
            pushes: vec![Push::default(); c.bodies.len()],
            quiet: vec![0.0; c.bodies.len()],
            model: c.clone(),
            params,
            pipeline: PhysicsPipeline::new(),
            islands: IslandManager::new(),
            broad: DefaultBroadPhase::default(),
            narrow: NarrowPhase::new(),
            bodies,
            colliders,
            constraints,
            multibody: MultibodyJointSet::new(),
            soft: SoftBodySet::new(),
            ccd: CCDSolver::new(),
            handles,
            inertias,
            joints,
            watched: false,
            contacts: Vec::new(),
        }
    }

    pub fn body_count(&self) -> usize {
        self.handles.len()
    }

    /// Where body `i` is and how it moves.
    pub fn motion(&self, i: usize) -> Motion {
        let b = &self.bodies[self.handles[i]];
        Motion {
            position: to_vec(b.translation()),
            orientation: to_quat(b.rotation()),
            linear_velocity: to_vec(b.linvel()),
            angular_velocity: to_vec(b.angvel()),
        }
    }

    /// The outputs joint `i` sends, as they read now.
    pub fn readings(&self, i: usize) -> Vec<(&'static str, Value)> {
        self.joints[i].readings(&self.model.joints[i])
    }

    /// Apply an event that reached the collection, one of its bodies or one of its joints.
    pub fn take(&mut self, part: Part, field: &str, input: Input) {
        match part {
            Part::Collection { .. } => match (field, input) {
                ("gravity", Input::Vec3(g)) => {
                    self.model.gravity = g;
                    for &h in &self.handles {
                        self.bodies[h].wake_up(true);
                    }
                }
                ("enabled", Input::Bool(on)) => self.model.enabled = on,
                _ => {}
            },
            Part::Body { body, .. } => self.take_body(body as usize, field, input),
            Part::Joint { joint, .. } => {
                let i = joint as usize;
                let Some(j) = self.model.joints.get_mut(i) else { return };
                set_joint_field(j, field, input);
                self.joints[i].dirty = true;
                for h in [j.body1, j.body2].into_iter().flatten().map(|b| self.handles[b]) {
                    self.bodies[h].wake_up(true);
                }
            }
        }
    }

    fn take_body(&mut self, i: usize, field: &str, input: Input) {
        let Some(m) = self.model.bodies.get_mut(i) else { return };
        let b = &mut self.bodies[self.handles[i]];
        b.wake_up(true);
        self.quiet[i] = 0.0;
        match (field, input) {
            ("position", Input::Vec3(p)) => b.set_translation(v(p), true),
            ("orientation", Input::Rotation(r)) => b.set_rotation(q(r), true),
            ("linearVelocity", Input::Vec3(a)) => b.set_linvel(v(a), true),
            ("angularVelocity", Input::Vec3(a)) => b.set_angvel(v(a), true),
            ("forces", Input::Vec3s(f)) => m.forces = f,
            ("torques", Input::Vec3s(t)) => m.torques = t,
            ("autoDamp", Input::Bool(on)) => m.auto_damp = on,
            ("linearDampingFactor", Input::Float(f)) => m.linear_damping = f,
            ("angularDampingFactor", Input::Float(f)) => m.angular_damping = f,
            ("enabled", Input::Bool(on)) => {
                b.set_enabled(on);
                b.wake_up(true);
            }
            ("useGlobalGravity", Input::Bool(on)) => b.set_gravity_scale(f32::from(u8::from(on)), true),
            ("fixed", Input::Bool(on)) => {
                b.set_body_type(if on { RigidBodyType::Fixed } else { RigidBodyType::Dynamic }, true);
                b.wake_up(true);
            }
            ("mass", Input::Float(mass)) if mass > 0.0 => {
                m.mass = mass;
                self.inertias[i] = mass::inertia(m);
                b.set_additional_mass_properties(mass_properties(m, self.inertias[i]), true);
            }
            ("centerOfMass", Input::Vec3(at)) => {
                m.center_of_mass = at;
                b.set_additional_mass_properties(mass_properties(m, self.inertias[i]), true);
            }
            _ => {}
        }
    }

    /// The touching points of this step, for the CollisionSensors (at most [`MAX_CONTACTS`]).
    fn gather_contacts(&mut self) {
        let unpack = |c: &Collider| ((c.user_data >> 32) as usize, c.user_data as u32);
        for pair in self.narrow.contact_pairs() {
            if !pair.has_any_active_contact() {
                continue;
            }
            let (Some(c1), Some(c2)) = (self.colliders.get(pair.collider1), self.colliders.get(pair.collider2)) else {
                continue;
            };
            let ((body1, geometry1), (body2, geometry2)) = (unpack(c1), unpack(c2));
            for m in pair.manifolds() {
                // Resting contacts float a hair apart (Rapier's prediction distance): within a centimetre counts.
                for p in m.points.iter().filter(|p| p.dist <= TOUCHING) {
                    if self.contacts.len() >= MAX_CONTACTS {
                        return;
                    }
                    let at = *c1.position() * p.local_p1;
                    self.contacts.push(Contact {
                        position: Vec3::from_array(at.to_array()),
                        normal: Vec3::from_array(m.data.normal.to_array()),
                        depth: (-p.dist).max(0.0),
                        body1,
                        body2,
                        geometry1,
                        geometry2,
                        bounce: c1.restitution().max(c2.restitution()),
                        friction: (c1.friction() * c2.friction()).sqrt(),
                    });
                }
            }
        }
    }

    /// Turn each free spinning body as its inertia has it (a lopsided body wobbles). A body on a joint
    /// is left to Rapier's own gyroscopic term, which its constraints damp less.
    fn spin(&mut self) {
        for (&h, inertia) in self.handles.iter().zip(&self.inertias) {
            let b = &mut self.bodies[h];
            if !moves(b) || b.gyroscopic_forces_enabled() {
                continue;
            }
            let turn = to_quat(b.rotation());
            let before = turn.inverse() * to_vec(b.angvel());
            let after = free_spin(*inertia, before, H);
            if after != before {
                b.set_angvel(v(turn * after), false);
            }
        }
    }

    /// Slow the bodies whose `autoDamp` is on: a force of -factor times the velocity and a torque of
    /// -factor times the angular velocity, solved implicitly so that no factor is too large.
    fn damp(&mut self) {
        for ((m, &h), inertia) in self.model.bodies.iter().zip(&self.handles).zip(&self.inertias) {
            let b = &mut self.bodies[h];
            if !m.auto_damp || !moves(b) {
                continue;
            }
            b.set_linvel(b.linvel() * (m.mass / (m.mass + H * m.linear_damping.max(0.0))), false);
            let turn = to_quat(b.rotation());
            let momentum = *inertia * (turn.inverse() * to_vec(b.angvel()));
            let resisted = *inertia + Mat3::from_diagonal(Vec3::splat(H * m.angular_damping.max(0.0)));
            b.set_angvel(v(turn * (resisted.inverse() * momentum)), false);
        }
    }

    /// `autoDisable`: a body that has stayed below both its speeds for its time stops and sleeps, until
    /// something touches it.
    fn rest(&mut self) {
        for ((m, &h), quiet) in self.model.bodies.iter().zip(&self.handles).zip(&mut self.quiet) {
            let Some(s) = m.auto_disable else { continue };
            let b = &mut self.bodies[h];
            if b.is_sleeping() {
                continue;
            }
            let slow = b.linvel().length() < s.linear_speed && b.angvel().length() < s.angular_speed;
            *quiet = if slow { *quiet + DT as f32 } else { 0.0 };
            if *quiet > s.time {
                b.sleep();
                *quiet = 0.0;
            }
        }
    }

    /// Put each body under its `forces` and `torques` and what its joints add.
    fn apply_forces(&mut self) {
        let sum = |b: &Body| Push { force: b.forces.iter().sum(), torque: b.torques.iter().sum() };
        let mut pushes: Vec<Push> = self.model.bodies.iter().map(sum).collect();
        for (joint, state) in self.model.joints.iter().zip(&self.joints) {
            state.push(joint, &self.bodies, &mut pushes);
        }
        for ((new, old), &h) in pushes.iter().zip(&self.pushes).zip(&self.handles) {
            if new != old {
                let b = &mut self.bodies[h];
                b.reset_forces(false);
                b.reset_torques(false);
                b.add_force(v(new.force), false);
                b.add_torque(v(new.torque), false);
            }
        }
        self.pushes = pushes;
    }

    /// Advance by one simulation step.
    pub fn step(&mut self) {
        if !self.model.enabled {
            return;
        }
        self.contacts.clear();
        for _ in 0..SUBSTEPS {
            for (joint, state) in self.model.joints.iter().zip(&mut self.joints) {
                state.prepare(joint, &self.bodies, &mut self.constraints);
            }
            self.spin();
            self.apply_forces();
            self.pipeline.step(
                v(self.model.gravity),
                &self.params,
                &mut self.islands,
                &mut self.broad,
                &mut self.narrow,
                &mut self.bodies,
                &mut self.colliders,
                &mut self.constraints,
                &mut self.multibody,
                &mut self.soft,
                &mut self.ccd,
                &(),
                &(),
            );
            self.damp();
            for (joint, state) in self.model.joints.iter().zip(&mut self.joints) {
                state.finish(joint, &self.bodies, H);
            }
        }
        self.rest();
        if self.watched {
            self.gather_contacts();
        }
    }
}

/// Set one field of a joint from an event.
fn set_joint_field(j: &mut Joint, field: &str, input: Input) {
    let value = match input {
        Input::Float(f) => f,
        Input::Strings(names) => {
            if field == "forceOutput" {
                j.outputs = names;
            }
            return;
        }
        // An empty MFString.
        Input::Vec3s(l) if l.is_empty() && field == "forceOutput" => {
            j.outputs.clear();
            return;
        }
        _ => return,
    };
    match (&mut j.kind, field) {
        (_, "stopBounce" | "stop1Bounce") => j.stop_bounce = value.clamp(0.0, 1.0),
        (JointKind::Hinge { min, .. }, "minAngle")
        | (JointKind::Slider { min, .. }, "minSeparation")
        | (JointKind::TwoAxis { min1: min, .. }, "minAngle1") => *min = value,
        (JointKind::Hinge { max, .. }, "maxAngle")
        | (JointKind::Slider { max, .. }, "maxSeparation")
        | (JointKind::TwoAxis { max1: max, .. }, "maxAngle1") => *max = value,
        (JointKind::Slider { force, .. }, "sliderForce") => *force = value,
        (JointKind::TwoAxis { drives: Some([a, b]), .. }, field) => match field {
            "desiredAngularVelocity1" => a.speed = value,
            "desiredAngularVelocity2" => b.speed = value,
            "maxTorque1" => a.max_torque = value.max(0.0),
            "maxTorque2" => b.max_torque = value.max(0.0),
            _ => {}
        },
        (JointKind::Motor { axes, .. }, field) => {
            let [one, two, three] = axes;
            let (axis, torque) = match field {
                "axis1Torque" => (one, true),
                "axis2Torque" => (two, true),
                "axis3Torque" => (three, true),
                "axis1Angle" => (one, false),
                "axis2Angle" => (two, false),
                "axis3Angle" => (three, false),
                _ => return,
            };
            if let Some(m) = axis {
                *(if torque { &mut m.torque } else { &mut m.angle }) = value;
            }
        }
        _ => {}
    }
}
