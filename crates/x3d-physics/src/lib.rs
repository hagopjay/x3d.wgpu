//! X3D 4 Rigid Body Physics for x3d.wgpu, simulated by [Rapier](https://rapier.rs).
//!
//! `x3d-scene` reads each `RigidBodyCollection` into data (`Scene::physics`) and draws every body's
//! collidables under a transform node the body owns. [`Physics`] builds a Rapier world from that
//! data and, on each [`Physics::step_to`], advances it in fixed 1/60 s steps, writes each body's
//! pose into its node, and sends `position_changed`, `orientation_changed`, `linearVelocity_changed`
//! and `angularVelocity_changed` along any ROUTE that reads the body. The same time always gives
//! the same state, so `render --time 3` is reproducible.
//!
//! ```no_run
//! let mut scene = x3d_scene::load("scenes/11_physics.x3d")?;
//! let mut physics = x3d_physics::Physics::new(&scene);
//! physics.step_to(&mut scene, 2.0); // two seconds of falling
//! # Ok::<(), x3d_scene::Error>(())
//! ```

use glam::{Quat, Vec3};
use rapier3d::prelude::*;
use x3d_scene::Scene;
use x3d_scene::physics::{ColliderShape, JointKind};
use x3d_scene::runtime::{Local, Trs, Value};

/// Simulation step, seconds.
pub const DT: f64 = 1.0 / 60.0;
/// The most steps one call runs (ten seconds), so a stalled tab does not freeze on return.
pub const MAX_STEPS_PER_CALL: u32 = 600;

fn v(a: Vec3) -> rapier3d::math::Vector {
    rapier3d::math::Vector::from_array(a.to_array())
}
fn q(a: Quat) -> rapier3d::math::Rotation {
    rapier3d::math::Rotation::from_array(a.to_array())
}

struct World {
    enabled: bool,
    gravity: rapier3d::math::Vector,
    params: IntegrationParameters,
    pipeline: PhysicsPipeline,
    islands: IslandManager,
    broad: DefaultBroadPhase,
    narrow: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    joints: ImpulseJointSet,
    multibody: MultibodyJointSet,
    soft: SoftBodySet,
    ccd: CCDSolver,
    /// Per X3D body: its Rapier handle, transform node and event-graph node.
    handles: Vec<(RigidBodyHandle, u32, Option<u32>)>,
}

/// The Rapier worlds of one scene, one per RigidBodyCollection.
pub struct Physics {
    worlds: Vec<World>,
    /// Simulated time, seconds since load.
    pub time: f64,
    /// Steps run so far.
    pub steps: u64,
}

impl std::fmt::Debug for Physics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Physics")
            .field("collections", &self.worlds.len())
            .field("bodies", &self.body_count())
            .field("time", &self.time)
            .finish()
    }
}

impl Physics {
    /// Build the worlds from the scene's RigidBodyCollections (as loaded: call it before stepping).
    pub fn new(scene: &Scene) -> Self {
        let worlds = scene.physics.iter().map(World::new).collect();
        Self { worlds, time: 0.0, steps: 0 }
    }

    /// True when the scene has no rigid bodies (nothing to do each frame).
    pub fn is_empty(&self) -> bool {
        self.body_count() == 0
    }

    pub fn body_count(&self) -> usize {
        self.worlds.iter().map(|w| w.handles.len()).sum()
    }

    /// Advance to `t` seconds after load in fixed steps, then write every body's pose into the
    /// scene and send its events. Returns true when anything moved. Going back in time rebuilds
    /// the worlds from the scene's initial data and runs forward again.
    pub fn step_to(&mut self, scene: &mut Scene, t: f64) -> bool {
        if t + 1e-9 < self.time {
            *self = Self::new(scene);
        }
        let mut n = 0;
        while self.time + DT <= t + 1e-9 && n < MAX_STEPS_PER_CALL {
            for w in &mut self.worlds {
                w.step();
            }
            self.time += DT;
            self.steps += 1;
            n += 1;
        }
        if n == 0 {
            return false;
        }
        if n == MAX_STEPS_PER_CALL {
            self.time = self.time.max(t); // drop the backlog rather than fall further behind
        }
        self.write_back(scene);
        true
    }

    fn write_back(&self, scene: &mut Scene) {
        let mut events = Vec::new();
        for w in &self.worlds {
            for &(h, node, anim) in &w.handles {
                let b = &w.bodies[h];
                let p = Vec3::from_array(b.translation().to_array());
                let r = Quat::from_array(b.rotation().to_array());
                if let Some(n) = scene.nodes.get_mut(node as usize) {
                    n.local = Local::Trs(Trs { translation: p, rotation: r, ..Trs::default() });
                }
                if let Some(a) = anim {
                    let lin = Vec3::from_array(b.linvel().to_array());
                    let ang = Vec3::from_array(b.angvel().to_array());
                    events.push((a, p, r, lin, ang));
                }
            }
        }
        scene.update_worlds();
        scene.update_light_worlds();
        for (a, p, r, lin, ang) in events {
            scene.emit(
                a,
                &[
                    ("position_changed", Value::Vec3(p)),
                    ("orientation_changed", Value::Rotation(r)),
                    ("linearVelocity_changed", Value::Vec3(lin)),
                    ("angularVelocity_changed", Value::Vec3(ang)),
                ],
                self.time,
            );
        }
    }

    /// Position of the body `DEF`ed `def`, in its collection's frame (for tests and tools).
    pub fn body_position(&self, scene: &Scene, def: &str) -> Option<Vec3> {
        for (c, w) in scene.physics.iter().zip(&self.worlds) {
            if let Some(i) = c.bodies.iter().position(|b| b.def.as_deref() == Some(def)) {
                let b = &w.bodies[w.handles[i].0];
                return Some(Vec3::from_array(b.translation().to_array()));
            }
        }
        None
    }
}

impl World {
    fn new(c: &x3d_scene::physics::BodyCollection) -> Self {
        let mut params = IntegrationParameters { dt: DT as f32, ..IntegrationParameters::default() };
        params.num_solver_iterations = (c.iterations as usize).clamp(1, 64);
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut handles = Vec::new();
        for b in &c.bodies {
            let builder = if b.fixed { RigidBodyBuilder::fixed() } else { RigidBodyBuilder::dynamic() };
            let rb = builder
                .pose(rapier3d::math::Pose::from_parts(v(b.position), q(b.orientation)))
                .linvel(v(b.linear_velocity))
                .angvel(v(b.angular_velocity))
                .linear_damping(b.linear_damping)
                .angular_damping(b.angular_damping)
                .enabled(b.enabled)
                .build();
            let h = bodies.insert(rb);
            let share = b.mass / b.colliders.len().max(1) as f32;
            for col in &b.colliders {
                let shape = match col.shape {
                    ColliderShape::Box { size } => ColliderBuilder::cuboid(size.x * 0.5, size.y * 0.5, size.z * 0.5),
                    ColliderShape::Sphere { radius } => ColliderBuilder::ball(radius),
                    ColliderShape::Cylinder { radius, height } => ColliderBuilder::cylinder(height * 0.5, radius),
                    ColliderShape::Cone { radius, height } => ColliderBuilder::cone(height * 0.5, radius),
                };
                let collider = shape
                    .position(rapier3d::math::Pose::from_parts(v(col.translation), q(col.rotation)))
                    .mass(share)
                    .friction(0.6)
                    .restitution(0.2)
                    .build();
                colliders.insert_with_parent(collider, h, &mut bodies);
            }
            handles.push((h, b.node, b.anim));
        }
        let mut joints = ImpulseJointSet::new();
        let mut world_anchor = None;
        for j in &c.joints {
            let mut end = |i: Option<usize>| match i {
                Some(i) => handles[i].0,
                None => *world_anchor.get_or_insert_with(|| bodies.insert(RigidBodyBuilder::fixed().build())),
            };
            let (b1, b2) = (end(j.body1), end(j.body2));
            // Anchors: the joint's anchorPoint in each body's own frame.
            let local = |h: RigidBodyHandle| bodies[h].position().inverse() * v(j.anchor);
            let (a1, a2) = (local(b1), local(b2));
            let data: GenericJoint = match j.kind {
                JointKind::Ball | JointKind::TwoAxis { .. } => {
                    SphericalJointBuilder::new().local_anchor1(a1).local_anchor2(a2).into()
                }
                JointKind::Hinge { axis, min, max } => {
                    let mut jb = RevoluteJointBuilder::new(v(axis)).local_anchor1(a1).local_anchor2(a2);
                    if min <= max && (max - min) < std::f32::consts::TAU - 1e-3 {
                        jb = jb.limits([min, max]);
                    }
                    jb.into()
                }
                JointKind::Slider { axis, min, max } => {
                    let mut jb = PrismaticJointBuilder::new(v(axis)).local_anchor1(a1).local_anchor2(a2);
                    if min <= max {
                        jb = jb.limits([min, max]);
                    }
                    jb.into()
                }
            };
            joints.insert(b1, b2, data, true);
        }
        Self {
            enabled: c.enabled,
            gravity: v(c.gravity),
            params,
            pipeline: PhysicsPipeline::new(),
            islands: IslandManager::new(),
            broad: DefaultBroadPhase::default(),
            narrow: NarrowPhase::new(),
            bodies,
            colliders,
            joints,
            multibody: MultibodyJointSet::new(),
            soft: SoftBodySet::new(),
            ccd: CCDSolver::new(),
            handles,
        }
    }

    fn step(&mut self) {
        if !self.enabled {
            return;
        }
        self.pipeline.step(
            self.gravity,
            &self.params,
            &mut self.islands,
            &mut self.broad,
            &mut self.narrow,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.joints,
            &mut self.multibody,
            &mut self.soft,
            &mut self.ccd,
            &(),
            &(),
        );
    }
}
