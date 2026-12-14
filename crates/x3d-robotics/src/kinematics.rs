use std::collections::{BTreeMap, BTreeSet};

use glam::{Quat, Vec3};

use crate::{
    error::{BridgeError, Result},
    model::{Joint, JointKind, Pose, RobotModel, Transform3},
};

/// How position limits are handled by FK and the ROS adapter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JointLimitPolicy {
    /// Reject a sample outside the URDF lower/upper interval (default; never silently alters measured state).
    #[default]
    Reject,
    /// Clamp to the declared interval. Useful for deliberately approximate playback data.
    Clamp,
    /// Preserve finite values even when they exceed the declared interval.
    Ignore,
}

impl RobotModel {
    /// A valid zero/home snapshot: scalar drivers start at zero, projected into
    /// their hard position interval when zero is not reachable.
    pub fn home_pose(&self) -> Pose {
        let positions = self
            .joints
            .iter()
            .filter(|joint| joint.kind.is_scalar() && joint.mimic.is_none())
            .map(|joint| {
                let mut value = 0.0_f64;
                if let Some(lower) = joint.limit.lower {
                    value = value.max(lower);
                }
                if let Some(upper) = joint.limit.upper {
                    value = value.min(upper);
                }
                (joint.name.clone(), value)
            })
            .collect();
        Pose { positions }
    }

    /// Resolve mimic joints and compute every link pose in the root-link frame.
    /// Missing scalar positions are zero. Joint values must be finite and satisfy
    /// URDF bounds by default.
    pub fn forward(&self, pose: &Pose) -> Result<BTreeMap<String, Transform3>> {
        self.forward_with_limits(pose, JointLimitPolicy::Reject)
    }

    pub fn forward_with_limits(
        &self,
        pose: &Pose,
        limit_policy: JointLimitPolicy,
    ) -> Result<BTreeMap<String, Transform3>> {
        let positions = self.resolve_joint_positions(pose, limit_policy)?;
        let mut world = BTreeMap::from([(self.root.clone(), Transform3::IDENTITY)]);
        let mut pending = vec![self.root.as_str()];

        while let Some(parent_name) = pending.pop() {
            let parent_pose = world[parent_name];
            if let Some(joint_indices) = self.children.get(parent_name) {
                // Push in reverse so traversal preserves the joint order in the URDF.
                for &index in joint_indices.iter().rev() {
                    let joint = &self.joints[index];
                    let value = positions.get(&joint.name).copied().unwrap_or(0.0);
                    let child_pose = parent_pose.compose(joint.origin).compose(joint_motion(joint, value)?);
                    world.insert(joint.child.clone(), child_pose);
                    pending.push(joint.child.as_str());
                }
            }
        }
        if world.len() != self.links.len() {
            return Err(BridgeError::model("/robot", "kinematic traversal did not reach every link"));
        }
        Ok(world)
    }

    /// Return one effective scalar value per movable joint, including mimic joints.
    pub fn resolve_joint_positions(
        &self,
        pose: &Pose,
        limit_policy: JointLimitPolicy,
    ) -> Result<BTreeMap<String, f64>> {
        let by_name: BTreeMap<&str, usize> =
            self.joints.iter().enumerate().map(|(index, joint)| (joint.name.as_str(), index)).collect();

        for (name, value) in &pose.positions {
            let Some(&index) = by_name.get(name.as_str()) else {
                return Err(BridgeError::State(format!("unknown joint `{name}`")));
            };
            let joint = &self.joints[index];
            if joint.kind.is_fixed() {
                return Err(BridgeError::State(format!("fixed joint `{name}` has no position")));
            }
            if joint.mimic.is_some() {
                return Err(BridgeError::State(format!("mimic joint `{name}` is derived; set its source joint")));
            }
            if !joint.kind.is_scalar() {
                return Err(unsupported(joint));
            }
            if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
                return Err(BridgeError::State(format!("joint `{name}` position is not finite f32 data")));
            }
        }

        let mut output = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        for joint in &self.joints {
            if joint.kind.is_fixed() {
                continue;
            }
            if !joint.kind.is_scalar() {
                return Err(unsupported(joint));
            }
            let value = resolve_one(joint, &by_name, &self.joints, pose, limit_policy, &mut output, &mut visiting)?;
            output.insert(joint.name.clone(), value);
        }
        Ok(output)
    }
}

pub(crate) fn joint_motion(joint: &Joint, position: f64) -> Result<Transform3> {
    let value = position as f32;
    if !value.is_finite() {
        return Err(BridgeError::State(format!("joint `{}` position is outside f32 range", joint.name)));
    }
    let motion = match &joint.kind {
        JointKind::Fixed => Transform3::IDENTITY,
        JointKind::Revolute | JointKind::Continuous => {
            Transform3::new(Vec3::ZERO, Quat::from_axis_angle(joint.axis, value))
        }
        JointKind::Prismatic => Transform3::new(joint.axis * value, Quat::IDENTITY),
        JointKind::Planar | JointKind::Floating | JointKind::Unsupported(_) => return Err(unsupported(joint)),
    };
    Ok(motion)
}

fn resolve_one(
    joint: &Joint,
    by_name: &BTreeMap<&str, usize>,
    joints: &[Joint],
    pose: &Pose,
    policy: JointLimitPolicy,
    resolved: &mut BTreeMap<String, f64>,
    visiting: &mut BTreeSet<String>,
) -> Result<f64> {
    if let Some(value) = resolved.get(&joint.name) {
        return Ok(*value);
    }
    if !visiting.insert(joint.name.clone()) {
        return Err(BridgeError::State(format!("mimic cycle reaches `{}`", joint.name)));
    }

    let raw = if let Some(mimic) = &joint.mimic {
        let source_index = by_name
            .get(mimic.joint.as_str())
            .copied()
            .ok_or_else(|| BridgeError::State(format!("mimic source `{}` no longer exists", mimic.joint)))?;
        let source = &joints[source_index];
        resolve_one(source, by_name, joints, pose, policy, resolved, visiting)? * mimic.multiplier + mimic.offset
    } else {
        pose.positions.get(&joint.name).copied().unwrap_or(0.0)
    };
    visiting.remove(&joint.name);

    if !raw.is_finite() || raw.abs() > f64::from(f32::MAX) {
        return Err(BridgeError::State(format!("joint `{}` position is not finite f32 data", joint.name)));
    }

    let value = if matches!(joint.kind, JointKind::Continuous) || policy == JointLimitPolicy::Ignore {
        raw
    } else {
        apply_limits(joint, raw, policy)?
    };
    resolved.insert(joint.name.clone(), value);
    Ok(value)
}

fn apply_limits(joint: &Joint, value: f64, policy: JointLimitPolicy) -> Result<f64> {
    let lower = joint.limit.lower;
    let upper = joint.limit.upper;
    let outside = lower.is_some_and(|limit| value < limit) || upper.is_some_and(|limit| value > limit);
    if !outside {
        return Ok(value);
    }

    match policy {
        JointLimitPolicy::Ignore => Ok(value),
        JointLimitPolicy::Reject => Err(BridgeError::State(format!(
            "joint `{}` position {value} exceeds its URDF limits [{} .. {}]",
            joint.name,
            lower.map_or_else(|| "-∞".to_owned(), |limit| limit.to_string()),
            upper.map_or_else(|| "+∞".to_owned(), |limit| limit.to_string()),
        ))),
        JointLimitPolicy::Clamp => {
            let clamped = lower.map_or(value, |limit| value.max(limit));
            Ok(upper.map_or(clamped, |limit| clamped.min(limit)))
        }
    }
}

fn unsupported(joint: &Joint) -> BridgeError {
    BridgeError::UnsupportedJoint { joint: joint.name.clone(), kind: joint.kind.urdf_name().to_owned() }
}
