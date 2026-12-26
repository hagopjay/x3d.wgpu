//! X3D 4 Rigid Body Physics (ISO/IEC 19775-1, clause 37), as data.
//!
//! The loader reads each `RigidBodyCollection` into a [`BodyCollection`]: its bodies (mass, pose,
//! velocities, damping, `fixed`), their collidables (CollidableShape / CollidableOffset with Box,
//! Sphere, Cylinder or Cone geometry; any other geometry collides as its bounding box) and the joints
//! between them. A body's collidables are drawn under a transform-tree node the body owns, so a
//! simulator only has to write [`Body::node`]'s translation and rotation each step. The simulator
//! itself lives in the `x3d-physics` crate (Rapier); this crate stays free of it.
//!
//! A body or joint named by a ROUTE becomes an event-graph node. The simulator sends what it does
//! (`position_changed`, a hinge's `angle`, ...; see `Scene::emit_all`), and takes the events that reach
//! it ([`Input`]) before its next step, so a Script can steer a body with `forces` and `torques`.
//!
//! Collisions: a collection's `collider` (a CollisionCollection, with CollisionSpaces inside it)
//! says which collidables touch, and with what bounce and friction ([`CollisionFilter`]); without
//! one, every collidable touches every other. A **CollisionSensor** watching that CollisionCollection
//! ([`CollisionSensor`]) gets the simulator's contacts each step as [`Contact`]s (19775-1 37.4.4's
//! fields) and sends `isActive`. **MotorJoint** turns body2 against body1 about up to three axes
//! ([`JointKind::Motor`]).

use glam::{Mat3, Quat, Vec3};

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
    /// The most speed overlapping bodies are pushed apart with, m/s (`maxCorrectionSpeed`; 0 when
    /// `errorCorrection` is 0). `None`: the simulator's own.
    pub max_correction_speed: Option<f32>,
    /// The event-graph node of this collection, when a ROUTE reaches it.
    pub anim: Option<u32>,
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
    /// `isActive`, as its simulator last saw it.
    pub active: bool,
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
    /// `autoDamp`: slow the body by its two factors (N·s/m and N·m·s/rad).
    pub auto_damp: bool,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub colliders: Vec<Collider>,
    /// The event-graph node of this body, when a ROUTE reads it.
    pub anim: Option<u32>,
    /// `forces` and `torques`, N and N·m in the collection's frame, applied at every step until changed.
    pub forces: Vec<Vec3>,
    pub torques: Vec<Vec3>,
    /// `inertia` about the centre of mass, in the body's axes (kg·m²). `None` when the file leaves it at
    /// its default, the identity: the body then turns as a solid of its `massDensityModel`, or of its
    /// collidables, or, with neither, with the identity (x3d-cpp's reading of 37.4.10).
    pub inertia: Option<Mat3>,
    /// The solid a `massDensityModel` gives.
    pub density_model: Option<ColliderShape>,
    pub use_gravity: bool,
    /// `autoDisable`, with the speeds and the time below which the body goes to sleep.
    pub auto_disable: Option<Sleep>,
    /// Where the body is and how it moves now: as authored until a simulator writes here.
    pub now: Motion,
}

/// A body's pose and velocities.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Motion {
    pub position: Vec3,
    pub orientation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
}

/// When an `autoDisable` body goes to sleep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sleep {
    pub linear_speed: f32,
    pub angular_speed: f32,
    pub time: f32,
}

/// An event into a physics node, kept until the simulator takes it before its next step.
#[derive(Debug, Clone, PartialEq)]
pub enum Input {
    Bool(bool),
    Float(f32),
    Vec3(Vec3),
    Rotation(Quat),
    Vec3s(Vec<Vec3>),
    Strings(Vec<String>),
}

/// The physics node an event-graph node stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Body { collection: u32, body: u32 },
    Joint { collection: u32, joint: u32 },
    Collection { collection: u32 },
}

/// The input fields a simulator takes, by the node they belong to.
pub const BODY_INPUTS: &[&str] = &[
    "position",
    "orientation",
    "linearVelocity",
    "angularVelocity",
    "forces",
    "torques",
    "mass",
    "centerOfMass",
    "enabled",
    "fixed",
    "useGlobalGravity",
    "autoDamp",
    "linearDampingFactor",
    "angularDampingFactor",
];
pub const JOINT_INPUTS: &[&str] = &[
    "forceOutput",
    "sliderForce",
    "axis1Torque",
    "axis2Torque",
    "axis3Torque",
    "axis1Angle",
    "axis2Angle",
    "axis3Angle",
    "desiredAngularVelocity1",
    "desiredAngularVelocity2",
    "maxTorque1",
    "maxTorque2",
    "minAngle",
    "maxAngle",
    "minAngle1",
    "maxAngle1",
    "minSeparation",
    "maxSeparation",
    "stopBounce",
    "stop1Bounce",
];
pub const COLLECTION_INPUTS: &[&str] = &["gravity", "enabled"];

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
    /// `force` (`sliderForce`, N) pushes the bodies apart along it.
    Slider { axis: Vec3, min: f32, max: f32, force: f32 },
    /// UniversalJoint and DoubleAxisHingeJoint: `axis1` turns with body1, `axis2` with body2, and the two
    /// keep the angle between them. A DoubleAxisHingeJoint may limit the turn about axis1 and has a motor
    /// on each axis; a UniversalJoint has no motors (`None`) and does not report its angles.
    TwoAxis { axis1: Vec3, axis2: Vec3, min1: f32, max1: f32, drives: Option<[Drive; 2]> },
    /// MotorJoint (19775-1 37.4.12): no hold on the bodies, but up to three motor axes, each
    /// turning body2 against body1 with its torque. Without `autoCalc`, `motorNAngle` is the angle
    /// given; and when no axis has a torque, the motors turn the bodies to the angles given.
    Motor { axes: [Option<MotorAxis>; 3], auto_calc: bool },
}

/// A DoubleAxisHingeJoint motor: up to `max_torque` (N·m) to turn at `speed` (rad/s). Zero torque: free.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Drive {
    pub speed: f32,
    pub max_torque: f32,
}

/// One MotorJoint axis. Axis 1 is fixed in the collection's frame, axis 2 turns with body1 and axis 3
/// with body2 (37.4.9).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotorAxis {
    pub axis: Vec3,
    /// `axisNAngle`, radians.
    pub angle: f32,
    /// `axisNTorque`, N·m.
    pub torque: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Joint {
    pub def: Option<String>,
    pub kind: JointKind,
    /// Indexes into the collection's bodies; `None` joins to the world.
    pub body1: Option<usize>,
    pub body2: Option<usize>,
    /// `anchorPoint`, in the collection's frame.
    pub anchor: Vec3,
    /// `stopBounce` (`stop1Bounce` of a DoubleAxisHingeJoint): the share of the speed kept, reversed, at a stop.
    pub stop_bounce: f32,
    /// `stopErrorCorrection` above 0: a body past a stop that moved is brought back to it.
    pub stop_corrects: bool,
    /// What the joint reads now, by output field, for the outputs `forceOutput` selects.
    pub readings: Vec<(&'static str, crate::runtime::Value)>,
    /// `forceOutput`: which outputs to send (`ALL`, `NONE` or their names).
    pub outputs: Vec<String>,
    /// The event-graph node of this joint, when a ROUTE reads or reaches it.
    pub anim: Option<u32>,
}

impl Joint {
    /// Whether `forceOutput` asks for output `name` (37.3.3).
    pub fn sends(&self, name: &str) -> bool {
        !self.outputs.iter().any(|o| o == "NONE") && self.outputs.iter().any(|o| o == "ALL" || o == name)
    }
}
