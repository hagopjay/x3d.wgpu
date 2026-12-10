//! X3D 4 Rigid Body Physics (ISO/IEC 19775-1, clause 37), as data.
//!
//! The loader reads each `RigidBodyCollection` into a [`BodyCollection`]: its bodies (mass, pose,
//! velocities, damping, `fixed`), their collidables (CollidableShape / CollidableOffset with Box,
//! Sphere, Cylinder or Cone geometry; any other geometry collides as its bounding box) and the joints
//! between them. A body's collidables are drawn under a transform-tree node the body owns, so a
//! simulator only has to write [`Body::node`]'s translation and rotation each step. The simulator
//! itself lives in the `x3d-physics` crate (Rapier); this crate stays free of it.
//!
//! A body named by a ROUTE becomes an event source: the simulator sends its `position_changed`
//! and `orientation_changed` (see `Scene::emit`), so a body can also drive any Transform.

use glam::{Quat, Vec3};

/// The Rigid Body Physics nodes the loader reads.
pub const PHYSICS_NODES: &[&str] = &[
    "RigidBodyCollection",
    "RigidBody",
    "CollidableShape",
    "CollidableOffset",
    "CollisionCollection",
    "CollisionSpace",
    "BallJoint",
    "SingleAxisHingeJoint",
    "SliderJoint",
    "UniversalJoint",
    "DoubleAxisHingeJoint",
    "MotorJoint",
];

#[derive(Debug, Clone, PartialEq, Default)]
pub struct BodyCollection {
    pub def: Option<String>,
    pub enabled: bool,
    pub gravity: Vec3,
    /// Solver iterations (`iterations`).
    pub iterations: u32,
    pub bodies: Vec<Body>,
    pub joints: Vec<Joint>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Body {
    pub def: Option<String>,
    /// Index into `Scene::nodes`: the node whose translation/rotation is this body's pose.
    pub node: u32,
    pub enabled: bool,
    /// A fixed body never moves (the floor).
    pub fixed: bool,
    pub mass: f32,
    pub center_of_mass: Vec3,
    pub position: Vec3,
    pub orientation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub colliders: Vec<Collider>,
    /// The event-graph node of this body, when a ROUTE reads it.
    pub anim: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ColliderShape {
    Box {
        size: Vec3,
    },
    Sphere {
        radius: f32,
    },
    /// Along Y, centred, like X3D's Cylinder.
    Cylinder {
        radius: f32,
        height: f32,
    },
    /// Along Y, centred, like X3D's Cone.
    Cone {
        radius: f32,
        height: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Collider {
    pub shape: ColliderShape,
    /// Placement in the body's frame (CollidableShape/CollidableOffset translation and rotation).
    pub translation: Vec3,
    pub rotation: Quat,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JointKind {
    /// BallJoint: anchor only.
    Ball,
    /// SingleAxisHingeJoint: turn about `axis`, limited to [min, max] radians when min ≤ max.
    Hinge { axis: Vec3, min: f32, max: f32 },
    /// SliderJoint: slide along `axis`, limited to [min, max] metres when min ≤ max.
    Slider { axis: Vec3, min: f32, max: f32 },
    /// UniversalJoint and DoubleAxisHingeJoint: two hinge axes (simulated as a ball joint with the
    /// twist about axis1 × axis2 locked).
    TwoAxis { axis1: Vec3, axis2: Vec3 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Joint {
    pub kind: JointKind,
    /// Indexes into the collection's bodies; `None` joins to the world.
    pub body1: Option<usize>,
    pub body2: Option<usize>,
    /// `anchorPoint`, in the collection's frame.
    pub anchor: Vec3,
}
