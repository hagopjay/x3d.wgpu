//! Rigid-body quantities a digital twin needs from the same model the X3D carries:
//! centre of mass, static gravity torques, the geometric Jacobian, manipulability,
//! and a damped-least-squares inverse kinematics. Pure f64, no dependencies beyond glam.
//!
//! Conventions: everything is in the robot's root-link frame (URDF, Z up, metres,
//! radians, newtons). "Holding torque" is what each actuator must supply to keep a
//! static pose against gravity (the negative of gravity's own torque on that joint).

use std::collections::BTreeMap;

use glam::{DMat3, DQuat, DVec3};

use crate::{
    error::{BridgeError, Result},
    kinematics::JointLimitPolicy,
    model::{JointKind, Pose, RobotModel, Transform3},
};

/// A point mass the robot carries, fixed to a link (a grasped part, a tool).
#[derive(Clone, Debug, PartialEq)]
pub struct Payload {
    pub link: String,
    /// Centre of mass in that link's frame.
    pub offset: DVec3,
    pub mass: f64,
}

/// Per-pose rigid-body summary.
#[derive(Clone, Debug, PartialEq)]
pub struct StaticState {
    pub total_mass: f64,
    pub com: DVec3,
    /// Holding torque (N·m) or force (N) per movable, non-mimic joint, in URDF order.
    pub holding: BTreeMap<String, f64>,
}

/// A frame on the robot: a link plus an offset in it.
#[derive(Clone, Debug, PartialEq)]
pub struct Tip {
    pub link: String,
    pub offset: DVec3,
}

fn d(t: Transform3) -> (DVec3, DQuat) {
    (t.translation.as_dvec3(), t.rotation.as_dquat().normalize())
}

impl RobotModel {
    /// Link poses in f64.
    fn world_f64(&self, pose: &Pose) -> Result<BTreeMap<String, (DVec3, DQuat)>> {
        Ok(self.forward_with_limits(pose, JointLimitPolicy::Ignore)?.into_iter().map(|(k, t)| (k, d(t))).collect())
    }

    /// Links on the child side of `joint` (its subtree), the child link included.
    pub fn subtree(&self, joint: &str) -> Vec<&str> {
        let Some(j) = self.joint(joint) else { return Vec::new() };
        let mut out = vec![j.child.as_str()];
        let mut i = 0;
        while i < out.len() {
            let link = out[i];
            for child in self.child_joints(link) {
                out.push(child.child.as_str());
            }
            i += 1;
        }
        out
    }

    /// Centre of mass, total mass and static holding torques for `pose` under gravity `g`
    /// (e.g. `(0, 0, -9.81)`), with optional payloads.
    pub fn static_state(&self, pose: &Pose, g: DVec3, payloads: &[Payload]) -> Result<StaticState> {
        let world = self.world_f64(pose)?;
        // Mass points: (link, world position, mass).
        let mut masses: Vec<(&str, DVec3, f64)> = Vec::new();
        for (name, link) in &self.links {
            if let Some(inertial) = &link.inertial {
                let (p, q) = world[name];
                masses.push((name, p + q * inertial.origin.translation.as_dvec3(), inertial.mass));
            }
        }
        for payload in payloads {
            let (p, q) = *world
                .get(&payload.link)
                .ok_or_else(|| BridgeError::State(format!("payload link `{}` is not in the model", payload.link)))?;
            masses.push((payload.link.as_str(), p + q * payload.offset, payload.mass));
        }
        let total_mass: f64 = masses.iter().map(|m| m.2).sum();
        let com =
            if total_mass > 0.0 { masses.iter().map(|m| m.1 * m.2).sum::<DVec3>() / total_mass } else { DVec3::ZERO };

        let mut holding = BTreeMap::new();
        for joint in self.joints.iter().filter(|j| j.kind.is_scalar() && j.mimic.is_none()) {
            let (frame_p, frame_q) = joint_world_frame(self, &world, &joint.name);
            let axis = frame_q * joint.axis.as_dvec3();
            let below: std::collections::BTreeSet<&str> = self.subtree(&joint.name).into_iter().collect();
            let mut tau = 0.0;
            for (link, p, m) in &masses {
                if !below.contains(link) {
                    continue;
                }
                let force = g * *m;
                tau += match joint.kind {
                    JointKind::Prismatic => axis.dot(force),
                    _ => axis.dot((*p - frame_p).cross(force)),
                };
            }
            holding.insert(joint.name.clone(), -tau);
        }
        Ok(StaticState { total_mass, com, holding })
    }

    /// World pose of a tip frame.
    pub fn tip_pose(&self, pose: &Pose, tip: &Tip) -> Result<(DVec3, DQuat)> {
        let world = self.world_f64(pose)?;
        let (p, q) = *world.get(&tip.link).ok_or_else(|| BridgeError::State(format!("no link `{}`", tip.link)))?;
        Ok((p + q * tip.offset, q))
    }

    /// Geometric Jacobian of `tip` (rows: linear xyz, angular xyz) with one column per
    /// actuated joint (URDF order; mimic followers fold into their source by the chain rule).
    pub fn jacobian(&self, pose: &Pose, tip: &Tip) -> Result<(Vec<String>, Vec<[f64; 6]>)> {
        let world = self.world_f64(pose)?;
        let (tp, tq) = world[&tip.link];
        let tip_p = tp + tq * tip.offset;
        let on_path: std::collections::BTreeSet<&str> = self.path_to(&tip.link).into_iter().collect();
        let names: Vec<String> = self.actuated_joint_names().map(str::to_owned).collect();
        let mut columns = vec![[0.0; 6]; names.len()];
        for joint in self.joints.iter().filter(|j| j.kind.is_scalar() && on_path.contains(j.name.as_str())) {
            // Which actuated joint drives this one, and with what gain.
            let (source, gain) = match &joint.mimic {
                Some(m) => (m.joint.as_str(), m.multiplier),
                None => (joint.name.as_str(), 1.0),
            };
            let Some(col) = names.iter().position(|n| n == source) else { continue };
            let (fp, fq) = joint_world_frame(self, &world, &joint.name);
            let axis = fq * joint.axis.as_dvec3();
            let (lin, ang) = match joint.kind {
                JointKind::Prismatic => (axis, DVec3::ZERO),
                _ => (axis.cross(tip_p - fp), axis),
            };
            for (k, v) in [lin.x, lin.y, lin.z, ang.x, ang.y, ang.z].into_iter().enumerate() {
                columns[col][k] += gain * v;
            }
        }
        Ok((names, columns))
    }

    /// Joints from the root to `link`.
    fn path_to(&self, link: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let mut at = link;
        while let Some(joint) = self.parent_joint(at) {
            out.push(joint.name.as_str());
            at = joint.parent.as_str();
        }
        out
    }

    /// Damped-least-squares IK towards a target position (and orientation, if given),
    /// starting from `seed`, with a null-space pull towards `rest` for redundant arms.
    /// Joints not on the tip's chain keep their seed values. Results stay within limits.
    pub fn solve_ik(&self, tip: &Tip, target: (DVec3, Option<DQuat>), seed: &Pose, rest: &Pose) -> Result<IkResult> {
        let names: Vec<String> = self.actuated_joint_names().map(str::to_owned).collect();
        let mut q: Vec<f64> = names.iter().map(|n| seed.positions.get(n).copied().unwrap_or(0.0)).collect();
        let limits: Vec<(f64, f64)> = names
            .iter()
            .map(|n| {
                let j = self.joint(n).expect("actuated");
                (j.limit.lower.unwrap_or(-1.0e9), j.limit.upper.unwrap_or(1.0e9))
            })
            .collect();
        let to_pose = |q: &[f64]| Pose::new(names.iter().cloned().zip(q.iter().copied()));
        let dims = if target.1.is_some() { 6 } else { 3 };
        let (mut err_p, mut err_r) = (f64::MAX, f64::MAX);
        let mut iterations = 0;
        for it in 0..200 {
            iterations = it + 1;
            let pose = to_pose(&q);
            let (p, r) = self.tip_pose(&pose, tip)?;
            let ep = target.0 - p;
            let er = target.1.map_or(DVec3::ZERO, |want| {
                let delta = (want * r.inverse()).normalize();
                let delta = if delta.w < 0.0 { -delta } else { delta };
                let (axis, angle) = delta.to_axis_angle();
                axis * angle
            });
            err_p = ep.length();
            err_r = er.length();
            if err_p < 1.0e-6 && err_r < 1.0e-5 {
                break;
            }
            let (_, columns) = self.jacobian(&pose, tip)?;
            let e = [ep.x, ep.y, ep.z, er.x, er.y, er.z];
            // dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e, plus (I − J⁺J)·k(rest − q) approximated by a small pull.
            let lambda2 = 0.02_f64.powi(2);
            let mut a = vec![vec![0.0; dims]; dims];
            for (r_i, row) in a.iter_mut().enumerate() {
                for (c_i, cell) in row.iter_mut().enumerate() {
                    *cell =
                        columns.iter().map(|c| c[r_i] * c[c_i]).sum::<f64>() + if r_i == c_i { lambda2 } else { 0.0 };
                }
            }
            let y = solve(a, e[..dims].to_vec()).ok_or_else(|| BridgeError::State("IK system is singular".into()))?;
            let mut dq: Vec<f64> = columns.iter().map(|c| (0..dims).map(|k| c[k] * y[k]).sum()).collect();
            // Null-space pull: project the rest-pose gradient away from what the task uses.
            let pull: Vec<f64> = names
                .iter()
                .zip(&q)
                .map(|(n, qi)| 0.05 * (rest.positions.get(n).copied().unwrap_or(*qi) - qi))
                .collect();
            let jp: Vec<f64> = (0..dims).map(|k| columns.iter().zip(&pull).map(|(c, p)| c[k] * p).sum()).collect();
            let mut a2 = vec![vec![0.0; dims]; dims];
            for (r_i, row) in a2.iter_mut().enumerate() {
                for (c_i, cell) in row.iter_mut().enumerate() {
                    *cell =
                        columns.iter().map(|c| c[r_i] * c[c_i]).sum::<f64>() + if r_i == c_i { 1.0e-6 } else { 0.0 };
                }
            }
            if let Some(y2) = solve(a2, jp) {
                for (i, c) in columns.iter().enumerate() {
                    dq[i] += pull[i] - (0..dims).map(|k| c[k] * y2[k]).sum::<f64>();
                }
            }
            let step = dq.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let scale = if step > 0.2 { 0.2 / step } else { 1.0 };
            for (i, qi) in q.iter_mut().enumerate() {
                *qi = (*qi + dq[i] * scale).clamp(limits[i].0, limits[i].1);
            }
        }
        Ok(IkResult { pose: to_pose(&q), position_error: err_p, orientation_error: err_r, iterations })
    }
}

/// Outcome of [`RobotModel::solve_ik`].
#[derive(Clone, Debug)]
pub struct IkResult {
    pub pose: Pose,
    pub position_error: f64,
    pub orientation_error: f64,
    pub iterations: usize,
}

/// World frame of a joint (parent link pose · joint origin), before its motion.
fn joint_world_frame(model: &RobotModel, world: &BTreeMap<String, (DVec3, DQuat)>, joint: &str) -> (DVec3, DQuat) {
    let j = model.joint(joint).expect("joint exists");
    let (pp, pq) = world[&j.parent];
    let (op, oq) = d(j.origin);
    (pp + pq * op, (pq * oq).normalize())
}

/// Translational manipulability √det(J_v J_vᵀ) and the principal axes of the velocity
/// ellipsoid (columns, unit) with their semi-axis lengths, largest first.
pub fn manipulability(columns: &[[f64; 6]]) -> (f64, [DVec3; 3], [f64; 3]) {
    let mut m = DMat3::ZERO;
    for c in columns {
        let v = DVec3::new(c[0], c[1], c[2]);
        m += DMat3::from_cols(v * v.x, v * v.y, v * v.z);
    }
    let (values, vectors) = symmetric_eigen(m);
    let det = values.iter().product::<f64>().max(0.0);
    let lengths = values.map(|v| v.max(0.0).sqrt());
    (det.sqrt(), vectors, lengths)
}

/// Eigen-decomposition of a symmetric 3×3 matrix (cyclic Jacobi), eigenvalues
/// descending with unit eigenvectors.
#[allow(clippy::needless_range_loop)] // index-form Jacobi reads like the textbook
pub fn symmetric_eigen(m: DMat3) -> ([f64; 3], [DVec3; 3]) {
    let mut a = m.to_cols_array_2d();
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..64 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off < 1.0e-18 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1.0e-300 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for row in &mut v {
                let (vp, vq) = (row[p], row[q]);
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    let mut pairs: Vec<(f64, DVec3)> =
        (0..3).map(|i| (a[i][i], DVec3::new(v[0][i], v[1][i], v[2][i]).normalize())).collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    ([pairs[0].0, pairs[1].0, pairs[2].0], [pairs[0].1, pairs[1].1, pairs[2].1])
}

/// Gaussian elimination with partial pivoting.
#[allow(clippy::needless_range_loop)]
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1.0e-14 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..n {
            let f = a[row][col] / a[col][col];
            for k in col..n {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        x[row] = (b[row] - (row + 1..n).map(|k| a[row][k] * x[k]).sum::<f64>()) / a[row][row];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigen_recovers_a_rotated_diagonal() {
        let r = DMat3::from_quat(DQuat::from_euler(glam::EulerRot::XYZ, 0.3, -0.7, 1.1));
        let m = r * DMat3::from_diagonal(DVec3::new(3.0, 2.0, 0.5)) * r.transpose();
        let (values, vectors) = symmetric_eigen(m);
        assert!((values[0] - 3.0).abs() < 1e-9 && (values[2] - 0.5).abs() < 1e-9);
        for (val, vec) in values.iter().zip(vectors) {
            assert!((m * vec - vec * *val).length() < 1e-9);
        }
    }
}
