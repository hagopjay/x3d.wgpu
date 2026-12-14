use std::collections::BTreeMap;

use glam::{Mat4, Quat, Vec3, Vec4};

/// A rigid transform expressed in the URDF link/joint frame conventions.
///
/// URDF's `<origin rpy="r p y">` uses fixed-axis roll, pitch, yaw, i.e.
/// `Rz(yaw) · Ry(pitch) · Rx(roll)`. Lengths are metres and angles radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform3 {
    pub translation: Vec3,
    pub rotation: Quat,
}

impl Transform3 {
    pub const IDENTITY: Self = Self { translation: Vec3::ZERO, rotation: Quat::IDENTITY };

    pub fn new(translation: Vec3, rotation: Quat) -> Self {
        Self { translation, rotation: rotation.normalize() }
    }

    /// Compose `self` (parent → frame A) with `local` (A → frame B).
    pub fn compose(self, local: Self) -> Self {
        Self {
            translation: self.translation + self.rotation * local.translation,
            rotation: (self.rotation * local.rotation).normalize(),
        }
    }

    pub fn matrix(self) -> Mat4 {
        Mat4::from_rotation_translation(self.rotation, self.translation)
    }
}

impl Default for Transform3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// A visual or collision primitive from URDF.
#[derive(Clone, Debug, PartialEq)]
pub enum Geometry {
    Box {
        size: Vec3,
    },
    Sphere {
        radius: f32,
    },
    /// URDF cylinders are centred on their local +Z axis.
    Cylinder {
        radius: f32,
        length: f32,
    },
    Mesh {
        filename: String,
        scale: Vec3,
    },
}

/// URDF material information. The bridge preserves source colours and texture URIs;
/// a renderer-facing [`crate::x3d::RobotStyle`] supplies the PBR interpretation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UrdfMaterial {
    pub name: Option<String>,
    /// URDF RGBA in the range 0..=1, when specified.
    pub color: Option<Vec4>,
    pub texture: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Visual {
    pub name: Option<String>,
    pub origin: Transform3,
    pub geometry: Geometry,
    pub material: Option<UrdfMaterial>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Collision {
    pub name: Option<String>,
    pub origin: Transform3,
    pub geometry: Geometry,
}

/// URDF's six independent entries for a symmetric inertia tensor.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InertiaTensor {
    pub ixx: f64,
    pub ixy: f64,
    pub ixz: f64,
    pub iyy: f64,
    pub iyz: f64,
    pub izz: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inertial {
    pub origin: Transform3,
    pub mass: f64,
    pub inertia: InertiaTensor,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    pub name: String,
    pub visuals: Vec<Visual>,
    pub collisions: Vec<Collision>,
    pub inertial: Option<Inertial>,
}

/// URDF joint type. Planar/floating and vendor-specific types are retained in the
/// model, but scalar forward kinematics reports them explicitly as unsupported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JointKind {
    Fixed,
    Revolute,
    Continuous,
    Prismatic,
    Planar,
    Floating,
    Unsupported(String),
}

impl JointKind {
    pub fn is_scalar(&self) -> bool {
        matches!(self, Self::Revolute | Self::Continuous | Self::Prismatic)
    }

    pub fn is_fixed(&self) -> bool {
        matches!(self, Self::Fixed)
    }

    pub fn urdf_name(&self) -> &str {
        match self {
            Self::Fixed => "fixed",
            Self::Revolute => "revolute",
            Self::Continuous => "continuous",
            Self::Prismatic => "prismatic",
            Self::Planar => "planar",
            Self::Floating => "floating",
            Self::Unsupported(name) => name,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointLimit {
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub effort: Option<f64>,
    pub velocity: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Mimic {
    pub joint: String,
    pub multiplier: f64,
    pub offset: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Joint {
    pub name: String,
    pub kind: JointKind,
    pub parent: String,
    pub child: String,
    /// Parent-link frame → joint frame.
    pub origin: Transform3,
    /// Unit axis expressed in the joint frame. URDF defaults it to +X.
    pub axis: Vec3,
    pub limit: JointLimit,
    pub mimic: Option<Mimic>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pose {
    /// Explicit joint positions, in radians for rotational joints and metres for prismatic joints.
    /// Missing scalar joints are zero. Mimic joints are derived from their source joint.
    pub positions: BTreeMap<String, f64>,
}

impl Pose {
    pub fn new(positions: impl IntoIterator<Item = (String, f64)>) -> Self {
        Self { positions: positions.into_iter().collect() }
    }

    pub fn with_position(mut self, joint: impl Into<String>, position: f64) -> Self {
        self.positions.insert(joint.into(), position);
        self
    }
}

/// A validated URDF kinematic tree plus source data needed by exporters and future
/// simulator adapters. Fields that define graph invariants are intentionally read-only.
#[derive(Clone, Debug)]
pub struct RobotModel {
    pub(crate) name: String,
    pub(crate) links: BTreeMap<String, Link>,
    pub(crate) joints: Vec<Joint>,
    pub(crate) root: String,
    /// Parent link → joint indices, preserving URDF document order.
    pub(crate) children: BTreeMap<String, Vec<usize>>,
    /// Child link → joint index.
    pub(crate) parent_joints: BTreeMap<String, usize>,
}

impl RobotModel {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn root(&self) -> &str {
        &self.root
    }

    pub fn links(&self) -> &BTreeMap<String, Link> {
        &self.links
    }

    pub fn joints(&self) -> &[Joint] {
        &self.joints
    }

    pub fn link(&self, name: &str) -> Option<&Link> {
        self.links.get(name)
    }

    pub fn joint(&self, name: &str) -> Option<&Joint> {
        self.joints.iter().find(|joint| joint.name == name)
    }

    /// The unique incoming joint for a child link, or `None` for the root link.
    pub fn parent_joint(&self, child_link: &str) -> Option<&Joint> {
        self.parent_joints.get(child_link).map(|&index| &self.joints[index])
    }

    /// Names accepted as scalar position inputs (mimic, fixed, planar and floating joints excluded).
    pub fn actuated_joint_names(&self) -> impl Iterator<Item = &str> {
        self.joints
            .iter()
            .filter(|joint| joint.kind.is_scalar() && joint.mimic.is_none())
            .map(|joint| joint.name.as_str())
    }

    pub fn has_meshes(&self) -> bool {
        self.links.values().any(|link| {
            link.visuals.iter().any(|visual| matches!(visual.geometry, Geometry::Mesh { .. }))
                || link.collisions.iter().any(|collision| matches!(collision.geometry, Geometry::Mesh { .. }))
        })
    }
}
