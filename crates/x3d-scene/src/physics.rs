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
//!
//! Collisions: a collection's `collider` (a CollisionCollection, with CollisionSpaces inside it)
//! says which collidables touch, and with what bounce and friction ([`CollisionFilter`]); without
//! one, every collidable touches every other. A **CollisionSensor** watching that CollisionCollection
//! ([`CollisionSensor`]) gets the simulator's contacts each step as [`Contact`]s (19775-1 37.4.4's
//! fields) and sends `isActive`. **MotorJoint** turns body2 against body1 about up to three axes
//! ([`JointKind::Motor`]).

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
    "CollisionSensor",
    "Contact",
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
    /// Its `collider` CollisionCollection, when it has one.
    pub collider: Option<CollisionFilter>,
}

/// A CollisionCollection (19775-1 37.4.3): which collidables touch, and how.
#[derive(Debug, Clone, PartialEq)]
pub struct CollisionFilter {
    pub enabled: bool,
    /// The collidables it holds, directly or through CollisionSpaces ([`Collider::collidable`] ids).
    pub members: Vec<u32>,
    /// Restitution: `bounce` when `appliedParameters` holds BOUNCE, else 0.
    pub bounce: f32,
    /// Below this approach speed (m/s) nothing bounces (`minBounceSpeed`).
    pub min_bounce_speed: f32,
    /// Friction: `frictionCoefficients` x when `appliedParameters` asks for user friction, else `None`
    /// (the simulator's default).
    pub friction: Option<f32>,
}

/// A CollisionSensor (19775-1 37.4.5): the contacts of a collection's collider, as events.
#[derive(Debug, Clone, PartialEq)]
pub struct CollisionSensor {
    pub def: Option<String>,
    pub enabled: bool,
    /// The RigidBodyCollection whose collider it watches (`None`: a collider no collection uses).
    pub collection: Option<u32>,
    /// Its event-graph node, when a ROUTE reads it.
    pub anim: Option<u32>,
}

/// A Contact (19775-1 37.4.4): where two collidables touch, as a CollisionSensor reports it.
#[derive(Debug, Clone, PartialEq)]
pub struct Contact {
    /// In the collection's frame.
    pub position: Vec3,
    /// From geometry1 into geometry2.
    pub normal: Vec3,
    /// How far they overlap (positive when they do).
    pub depth: f32,
    /// The bodies (indices into the collection's `bodies`) and collidables ([`Collider::collidable`]).
    pub body1: usize,
    pub body2: usize,
    pub geometry1: u32,
    pub geometry2: u32,
    pub bounce: f32,
    pub friction: f32,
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
    /// The collidable nodes it came from, as ids a CollisionCollection lists: the CollidableShape
    /// and the outermost CollidableOffset around it (the same id when it stands alone).
    pub collidable: [u32; 2],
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
    /// MotorJoint (19775-1 37.4.12): no hold on the bodies, but up to three motor axes. With
    /// `autoCalc` each axis turns body2 against body1 with its torque; without, each holds the
    /// bodies at its angle.
    Motor { axes: [Option<MotorAxis>; 3], auto_calc: bool },
}

/// One MotorJoint axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotorAxis {
    pub axis: Vec3,
    /// `axisNAngle`, radians.
    pub angle: f32,
    /// `axisNTorque`, N·m.
    pub torque: f32,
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
