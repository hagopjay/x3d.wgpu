use std::collections::{BTreeMap, BTreeSet};

use crate::{
    error::{BridgeError, Result},
    kinematics::JointLimitPolicy,
    model::{Pose, RobotModel},
};

/// Transport-neutral semantic subset of `sensor_msgs/msg/JointState`.
///
/// ROS uses `builtin_interfaces/Time` in the header; it is represented here as
/// signed nanoseconds so the core crate does not depend on a ROS installation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JointState {
    pub stamp_ns: i64,
    pub frame_id: String,
    pub name: Vec<String>,
    pub position: Vec<f64>,
    pub velocity: Vec<f64>,
    pub effort: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StampedPose {
    pub stamp_ns: i64,
    pub frame_id: String,
    pub pose: Pose,
    pub velocity: BTreeMap<String, f64>,
    pub effort: BTreeMap<String, f64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UnknownJointPolicy {
    /// Ignore names outside this model (the default; useful on shared ROS topics).
    #[default]
    Ignore,
    /// Reject the entire sample if any name is not a non-mimic scalar joint in this model.
    Reject,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StaleMessagePolicy {
    /// Drop older non-zero ROS timestamps without changing the held state (default).
    #[default]
    Drop,
    /// Return a state error when an older non-zero timestamp arrives.
    Reject,
    /// Accept out-of-order messages in arrival order.
    Accept,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointStateConfig {
    pub unknown_joints: UnknownJointPolicy,
    pub stale_messages: StaleMessagePolicy,
    pub limits: JointLimitPolicy,
    /// When false, every non-mimic scalar joint must be present in every message
    /// that carries positions. ROS producers commonly publish partial updates.
    pub allow_partial: bool,
    /// Overshoot past a hard limit (radians or metres) treated as sensor noise: such a
    /// sample is clamped onto the limit and reported in `IngestReport::clamped`, whatever
    /// `limits` says. Beyond it, `limits` decides. Zero (the default) disables the band.
    ///
    /// Why: a joint parked on its hard stop (an open gripper) reads a hair past it half
    /// the time. `Reject` then discards a third of a healthy stream, while `Clamp` would
    /// also swallow a wildly wrong reading. A band of ~1e-3 keeps both properties.
    pub limit_tolerance: f64,
}

impl Default for JointStateConfig {
    fn default() -> Self {
        Self {
            unknown_joints: UnknownJointPolicy::Ignore,
            stale_messages: StaleMessagePolicy::Drop,
            limits: JointLimitPolicy::Reject,
            allow_partial: true,
            limit_tolerance: 0.0,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IngestReport {
    pub accepted_positions: usize,
    pub ignored_unknown: usize,
    pub clamped: Vec<String>,
    pub stale: bool,
}

/// Validates ROS-shaped samples and atomically maintains the last complete pose.
/// A malformed message never partially mutates `latest`.
#[derive(Clone, Debug, Default)]
pub struct JointStateAdapter {
    config: JointStateConfig,
    latest: Option<StampedPose>,
}

impl JointStateAdapter {
    pub fn new(config: JointStateConfig) -> Self {
        Self { config, latest: None }
    }

    pub fn config(&self) -> JointStateConfig {
        self.config
    }

    pub fn latest(&self) -> Option<&StampedPose> {
        self.latest.as_ref()
    }

    pub fn reset(&mut self) {
        self.latest = None;
    }

    /// Validate and ingest one semantic JointState message.
    ///
    /// Per ROS conventions, velocity and effort arrays may be empty; otherwise
    /// each array must align with `name`. Position-bearing messages may be partial
    /// when `allow_partial` is set. Unknown names are ignored by default.
    pub fn ingest(&mut self, msg: JointState, model: &RobotModel) -> Result<IngestReport> {
        validate_lengths(&msg)?;
        validate_unique_names(&msg.name)?;
        validate_finite("position", &msg.position, &msg.name)?;
        validate_finite("velocity", &msg.velocity, &msg.name)?;
        validate_finite("effort", &msg.effort, &msg.name)?;

        if let Some(previous) = &self.latest {
            let stamps_are_set = msg.stamp_ns != 0 && previous.stamp_ns != 0;
            if stamps_are_set && msg.stamp_ns < previous.stamp_ns {
                match self.config.stale_messages {
                    StaleMessagePolicy::Drop => return Ok(IngestReport { stale: true, ..IngestReport::default() }),
                    StaleMessagePolicy::Reject => {
                        return Err(BridgeError::State(format!(
                            "stale JointState timestamp {} is older than {}",
                            msg.stamp_ns, previous.stamp_ns
                        )));
                    }
                    StaleMessagePolicy::Accept => {}
                }
            }
        }

        let known: BTreeSet<&str> = model.actuated_joint_names().collect();
        let unknown: Vec<&str> = msg.name.iter().map(String::as_str).filter(|name| !known.contains(name)).collect();
        if self.config.unknown_joints == UnknownJointPolicy::Reject && !unknown.is_empty() {
            return Err(BridgeError::State(format!("unknown or non-actuated joint `{}`", unknown[0])));
        }

        if !msg.position.is_empty() && !self.config.allow_partial {
            let present: BTreeSet<&str> = msg.name.iter().map(String::as_str).collect();
            if let Some(missing) = known.iter().find(|name| !present.contains(**name)) {
                return Err(BridgeError::State(format!("JointState is missing actuated joint `{missing}`")));
            }
        }

        let mut candidate = self.latest.clone().unwrap_or_else(|| StampedPose {
            stamp_ns: 0,
            frame_id: String::new(),
            pose: model.home_pose(),
            velocity: BTreeMap::new(),
            effort: BTreeMap::new(),
        });
        let mut report = IngestReport { ignored_unknown: unknown.len(), ..IngestReport::default() };

        for (index, name) in msg.name.iter().enumerate() {
            if !known.contains(name.as_str()) {
                continue;
            }
            if !msg.position.is_empty() {
                let mut value = msg.position[index];
                if !value.is_finite() {
                    return Err(BridgeError::State(format!("joint `{name}` position is not finite")));
                }
                let joint = model.joint(name).expect("known joint name came from the model");
                let tolerance = self.config.limit_tolerance.max(0.0);
                if tolerance > 0.0 && !matches!(joint.kind, crate::model::JointKind::Continuous) {
                    let over = joint.limit.upper.filter(|upper| value > *upper && value - *upper <= tolerance);
                    let under = joint.limit.lower.filter(|lower| value < *lower && *lower - value <= tolerance);
                    if let Some(limit) = over.or(under) {
                        value = limit;
                        report.clamped.push(name.clone());
                    }
                }
                let outside = joint.limit.lower.is_some_and(|lower| value < lower)
                    || joint.limit.upper.is_some_and(|upper| value > upper);
                if !matches!(joint.kind, crate::model::JointKind::Continuous)
                    && self.config.limits != JointLimitPolicy::Ignore
                    && outside
                {
                    {
                        match self.config.limits {
                            JointLimitPolicy::Reject => {
                                return Err(BridgeError::State(format!(
                                    "joint `{name}` position {value} exceeds its URDF limits"
                                )));
                            }
                            JointLimitPolicy::Clamp => {
                                if let Some(lower) = joint.limit.lower {
                                    value = value.max(lower);
                                }
                                if let Some(upper) = joint.limit.upper {
                                    value = value.min(upper);
                                }
                                report.clamped.push(name.clone());
                            }
                            JointLimitPolicy::Ignore => {}
                        }
                    }
                }
                if value.abs() > f64::from(f32::MAX) {
                    return Err(BridgeError::State(format!("joint `{name}` position is outside f32 range")));
                }
                candidate.pose.positions.insert(name.clone(), value);
                report.accepted_positions += 1;
            }
            if !msg.velocity.is_empty() {
                candidate.velocity.insert(name.clone(), msg.velocity[index]);
            }
            if !msg.effort.is_empty() {
                candidate.effort.insert(name.clone(), msg.effort[index]);
            }
        }

        // Validate derived mimic values and the held pose before committing the sample.
        model.resolve_joint_positions(&candidate.pose, self.config.limits)?;
        candidate.stamp_ns = msg.stamp_ns;
        candidate.frame_id = msg.frame_id;
        self.latest = Some(candidate);
        Ok(report)
    }
}

fn validate_lengths(msg: &JointState) -> Result<()> {
    let n = msg.name.len();
    for (field, len) in
        [("position", msg.position.len()), ("velocity", msg.velocity.len()), ("effort", msg.effort.len())]
    {
        if len != 0 && len != n {
            return Err(BridgeError::State(format!("name and {field} arrays differ in length ({n} vs {len})")));
        }
    }
    Ok(())
}

fn validate_unique_names(names: &[String]) -> Result<()> {
    let mut seen = BTreeSet::new();
    for name in names {
        if name.trim().is_empty() {
            return Err(BridgeError::State("joint name is empty".into()));
        }
        if !seen.insert(name) {
            return Err(BridgeError::State(format!("duplicate joint name `{name}`")));
        }
    }
    Ok(())
}

fn validate_finite(field: &str, values: &[f64], names: &[String]) -> Result<()> {
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            let name = names.get(index).map_or("<unknown>", String::as_str);
            return Err(BridgeError::State(format!("joint `{name}` {field} is not finite")));
        }
    }
    Ok(())
}
