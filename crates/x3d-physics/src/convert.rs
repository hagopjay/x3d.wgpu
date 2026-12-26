//! Between the scene's vectors and Rapier's, which may come from different versions of `glam`.

use glam::{Quat, Vec3};
use rapier3d::math::{Pose, Rotation, Vector};

pub(crate) fn v(a: Vec3) -> Vector {
    Vector::from_array(a.to_array())
}

pub(crate) fn q(a: Quat) -> Rotation {
    Rotation::from_array(a.to_array())
}

pub(crate) fn pose(at: Vec3, turn: Quat) -> Pose {
    Pose::from_parts(v(at), q(turn))
}

pub(crate) fn to_vec(a: Vector) -> Vec3 {
    Vec3::from_array(a.to_array())
}

pub(crate) fn to_quat(a: &Rotation) -> Quat {
    Quat::from_array(a.to_array())
}
