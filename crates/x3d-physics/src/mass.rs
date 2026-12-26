//! Mass, centre of mass and inertia of a body (19775-1 37.4.10).

use glam::{Mat3, Vec3};
use x3d_scene::physics::{Body, ColliderShape};

/// The thinnest a solid counts as, so a flat collidable still has an inertia.
const THIN: f32 = 1e-4;

/// Volume, centre of mass and principal moments (for unit mass, about that centre) of a uniform solid,
/// in the frame its collidable centres on.
fn solid(shape: ColliderShape) -> (f32, Vec3, Vec3) {
    use std::f32::consts::PI;
    match shape {
        ColliderShape::Box { size } => {
            let s = size.abs().max(Vec3::splat(THIN));
            let q = s * s / 12.0;
            (s.x * s.y * s.z, Vec3::ZERO, Vec3::new(q.y + q.z, q.x + q.z, q.x + q.y))
        }
        ColliderShape::Sphere { radius } => {
            let r = radius.max(THIN);
            (4.0 / 3.0 * PI * r.powi(3), Vec3::ZERO, Vec3::splat(0.4 * r * r))
        }
        ColliderShape::Cylinder { radius, height } => {
            let (r, h) = (radius.max(THIN), height.max(THIN));
            let across = (3.0 * r * r + h * h) / 12.0;
            (PI * r * r * h, Vec3::ZERO, Vec3::new(across, r * r / 2.0, across))
        }
        ColliderShape::Cone { radius, height } => {
            let (r, h) = (radius.max(THIN), height.max(THIN));
            let across = 3.0 * (r * r / 20.0 + h * h / 80.0);
            (PI * r * r * h / 3.0, Vec3::new(0.0, -h / 4.0, 0.0), Vec3::new(across, 0.3 * r * r, across))
        }
    }
}

/// The inertia of a point mass at `r`.
fn point(mass: f32, r: Vec3) -> Mat3 {
    let outer = Mat3::from_cols(r * r.x, r * r.y, r * r.z);
    (Mat3::from_diagonal(Vec3::splat(r.length_squared())) - outer) * mass
}

/// The body's inertia about its centre of mass, in its own axes: the one authored, else that of its
/// `massDensityModel`, else that of its collidables as uniform solids, else the identity.
pub(crate) fn inertia(b: &Body) -> Mat3 {
    if let Some(i) = b.inertia {
        return i;
    }
    if let Some(shape) = b.density_model {
        return Mat3::from_diagonal(solid(shape).2 * b.mass);
    }
    if b.colliders.is_empty() {
        return Mat3::IDENTITY;
    }
    let parts: Vec<_> = b
        .colliders
        .iter()
        .map(|c| {
            let (volume, centre, moments) = solid(c.shape);
            (volume, c.translation + c.rotation * centre, Mat3::from_quat(c.rotation), moments)
        })
        .collect();
    let volume: f32 = parts.iter().map(|p| p.0).sum();
    let centre = parts.iter().map(|p| p.1 * p.0).sum::<Vec3>() / volume;
    parts.into_iter().fold(Mat3::ZERO, |sum, (v, at, turn, moments)| {
        let mass = b.mass * v / volume;
        sum + turn * Mat3::from_diagonal(moments * mass) * turn.transpose() + point(mass, at - centre)
    })
}
