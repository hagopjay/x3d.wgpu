//! X3D 4 Rigid Body Physics for x3d.wgpu, simulated by [Rapier](https://rapier.rs).
//!
//! `x3d-scene` reads each `RigidBodyCollection` into data (`Scene::physics`) and draws every body's
//! collidables under a transform node the body owns. [`Physics`] builds a Rapier world from that
//! data and, on each [`Physics::step_to`], takes the events that reached its bodies and joints,
//! advances in fixed 1/60 s steps ([`SUBSTEPS`] solver steps each), writes each body's pose into its
//! node, and sends what changed along any ROUTE: a body's `position_changed`, `orientation_changed`,
//! `linearVelocity_changed` and `angularVelocity_changed`, and the joint outputs `forceOutput` selects.
//! The same time and the same events always give the same state, so `render --time 3` is reproducible.
//!
//! A body moves by its mass, inertia, `forces`, `torques`, gravity and damping, with or without
//! collidables. [`mjcf`] writes a collection as a MuJoCo model, so a second engine can check this one.
//!
//! A collection's `collider` (CollisionCollection) picks which collidables touch and sets their
//! bounce and friction; a CollisionSensor watching it gets each step's contacts ([`Physics::contacts`])
//! and sends `isActive` when they start and stop.
//!
//! ```no_run
//! let mut scene = x3d_scene::load("scenes/11_physics.x3d")?;
//! let mut physics = x3d_physics::Physics::new(&scene);
//! physics.step_to(&mut scene, 2.0); // two seconds of falling
//! # Ok::<(), x3d_scene::Error>(())
//! ```

mod convert;
mod joints;
mod mass;
mod mjcf;
mod world;

pub use mjcf::mjcf;

use glam::Vec3;
use world::World;
use x3d_scene::Scene;
use x3d_scene::physics::{Contact, Motion, Part};
use x3d_scene::runtime::{Local, Trs, Value};

/// Simulation step, seconds.
pub const DT: f64 = 1.0 / 60.0;
/// Solver steps in one simulation step.
pub const SUBSTEPS: u32 = 4;
/// The most steps one call runs (ten seconds), so a stalled tab does not freeze on return.
pub const MAX_STEPS_PER_CALL: u32 = 600;
/// The most contacts a collection reports per step.
pub const MAX_CONTACTS: usize = 256;

/// A CollisionSensor's state between steps.
#[derive(Debug, Clone)]
struct Sensor {
    world: Option<usize>,
    enabled: bool,
    anim: Option<u32>,
    active: bool,
}

/// The Rapier worlds of one scene, one per RigidBodyCollection.
pub struct Physics {
    worlds: Vec<World>,
    sensors: Vec<Sensor>,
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
        let sensors: Vec<Sensor> = scene
            .collision_sensors
            .iter()
            .map(|s| Sensor {
                world: s.collection.map(|c| c as usize),
                enabled: s.enabled,
                anim: s.anim,
                active: false,
            })
            .collect();
        let mut worlds: Vec<World> = scene.physics.iter().map(World::new).collect();
        for s in sensors.iter().filter(|s| s.enabled) {
            if let Some(w) = s.world.and_then(|w| worlds.get_mut(w)) {
                w.watched = true;
            }
        }
        Self { worlds, sensors, time: 0.0, steps: 0 }
    }

    /// True when the scene has no rigid bodies (nothing to do each frame).
    pub fn is_empty(&self) -> bool {
        self.body_count() == 0
    }

    pub fn body_count(&self) -> usize {
        self.worlds.iter().map(World::body_count).sum()
    }

    /// Take the events that reached bodies and joints, advance to `t` seconds after load in fixed steps,
    /// then write every body's pose into the scene and send its events. Returns true when anything moved.
    /// Going back in time rebuilds the worlds from the scene's initial data and runs forward again.
    pub fn step_to(&mut self, scene: &mut Scene, t: f64) -> bool {
        let rewound = t + 1e-9 < self.time;
        if rewound {
            *self = Self::new(scene);
        }
        let inputs = scene.take_physics_inputs();
        let touched = rewound || !inputs.is_empty();
        for (part, field, value) in inputs {
            let (Part::Body { collection, .. } | Part::Joint { collection, .. } | Part::Collection { collection }) =
                part;
            if let Some(w) = self.worlds.get_mut(collection as usize) {
                w.take(part, field, value);
            }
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
        if n == 0 && !touched {
            return false;
        }
        if n == MAX_STEPS_PER_CALL {
            self.time = self.time.max(t); // drop the backlog rather than fall further behind
        }
        self.write_back(scene);
        true
    }

    /// CollisionSensor `sensor`'s contacts after the last step (empty when it is disabled or its
    /// collider belongs to no collection): 19775-1 37.4.4's Contact fields, in the collection's frame.
    pub fn contacts(&self, sensor: usize) -> &[Contact] {
        self.sensors
            .get(sensor)
            .filter(|s| s.enabled)
            .and_then(|s| self.worlds.get(s.world?))
            .map_or(&[], |w| &w.contacts)
    }

    /// Whether CollisionSensor `sensor` saw contacts at the last step (its `isActive`).
    pub fn sensor_active(&self, sensor: usize) -> bool {
        self.sensors.get(sensor).is_some_and(|s| s.active)
    }

    /// Write poses, velocities and joint readings into the scene, and send what changed in one cascade.
    fn write_back(&mut self, scene: &mut Scene) {
        let mut events: Vec<(u32, &'static str, Value)> = Vec::new();
        // CollisionSensors: `isActive` when contacts start and stop.
        for (s, sensor) in self.sensors.iter_mut().zip(&mut scene.collision_sensors) {
            let active = s.enabled && s.world.and_then(|w| self.worlds.get(w)).is_some_and(|w| !w.contacts.is_empty());
            if active != s.active {
                s.active = active;
                sensor.active = active;
                events.extend(s.anim.map(|a| (a, "isActive", Value::Bool(active))));
            }
        }
        let Scene { nodes, physics, .. } = scene;
        for (collection, w) in physics.iter_mut().zip(&self.worlds) {
            for (i, body) in collection.bodies.iter_mut().enumerate() {
                let now = w.motion(i);
                if let Some(n) = nodes.get_mut(body.node as usize) {
                    n.local =
                        Local::Trs(Trs { translation: now.position, rotation: now.orientation, ..Trs::default() });
                }
                if let Some(a) = body.anim {
                    let fields = |m: Motion| {
                        [
                            ("position_changed", Value::Vec3(m.position)),
                            ("orientation_changed", Value::Rotation(m.orientation)),
                            ("linearVelocity_changed", Value::Vec3(m.linear_velocity)),
                            ("angularVelocity_changed", Value::Vec3(m.angular_velocity)),
                        ]
                    };
                    let changed = fields(now).into_iter().zip(fields(body.now)).filter(|(new, old)| new != old);
                    events.extend(changed.map(|((f, v), _)| (a, f, v)));
                }
                body.now = now;
            }
            for (i, joint) in collection.joints.iter_mut().enumerate() {
                let readings = w.readings(i);
                if let Some(a) = joint.anim {
                    let changed = readings.iter().filter(|r| !joint.readings.contains(r));
                    events.extend(changed.map(|&(f, v)| (a, f, v)));
                }
                joint.readings = readings;
            }
        }
        scene.update_worlds();
        scene.update_light_worlds();
        scene.emit_all(events, self.time);
    }

    /// Position of the body `DEF`ed `def`, in its collection's frame (for tests and tools).
    pub fn body_position(&self, scene: &Scene, def: &str) -> Option<Vec3> {
        for (c, w) in scene.physics.iter().zip(&self.worlds) {
            if let Some(i) = c.bodies.iter().position(|b| b.def.as_deref() == Some(def)) {
                return Some(w.motion(i).position);
            }
        }
        None
    }
}
