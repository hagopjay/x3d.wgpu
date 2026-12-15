//! The HAnim component (19775-1 clause 26, ISO/IEC 19774): humanoids, their skeleton and skin.
//!
//! 🎨 **Skinning.** An HAnimHumanoid's skin is one set of points (`skinCoord`) shared by its skin Shapes. Each
//! HAnimJoint lists the skin points it moves (`skinCoordIndex`) and by how much (`skinCoordWeight`). The pose the
//! file loads in is the *bind pose*: for joint `j`, `Bⱼ` is its matrix in the humanoid's space then. When the
//! joints move to `Mⱼ`, a point `p` goes to `p + Σⱼ wⱼ·(Mⱼ·Bⱼ⁻¹·p − p)` (linear blend skinning, with any weight
//! the joints leave over keeping the point where it was). The joints are ordinary nodes of the transform tree,
//! so anything that moves a Transform moves a joint: interpolators, followers, Scripts, HAnimMotion.
//!
//! The skin is posed on the CPU into the same rewritable vertex buffer a CoordinateInterpolator uses
//! ([`crate::scene::Morph`]), so every renderer backend (WebGL2 too) draws it. A humanoid is posed only when one
//! of its joints moved.
//!
//! **Displacers** (HAnimDisplacer) push listed points by `weight × displacements` before skinning: on a joint
//! they move skin points, on a segment the points of the segment's own `coord`. **HAnimMotion** plays frames of
//! channel data (BVH-style `Xposition … Zrotation`, angles in radians as X3D's default unit) onto the joints it
//! names, one frame every `frameDuration` seconds, with `loop`, `startFrame` / `endFrame`, `frameIncrement`,
//! `next` / `previous` and `enabled`.

use glam::{Mat4, Quat, Vec3};

use crate::Scene;

/// The HAnim nodes the loader reads (the support table's rows).
pub const HANIM_NODES: &[&str] =
    &["HAnimHumanoid", "HAnimJoint", "HAnimSegment", "HAnimSite", "HAnimDisplacer", "HAnimMotion", "HAnimPose"];

/// A displacer: points pushed by `weight × displacements`.
#[derive(Debug, Clone, PartialEq)]
pub struct Displacer {
    pub indices: Vec<u32>,
    pub displacements: Vec<Vec3>,
    pub weight: f32,
}

/// One set of skin points and the meshes drawn from it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Skin {
    /// The transform node whose space the points are in (the humanoid's, or a segment's joint).
    pub space: u32,
    /// The joints' transform nodes and the inverse of each one's bind matrix (in `space`).
    pub joints: Vec<u32>,
    pub bind_inverse: Vec<Mat4>,
    /// The points in the bind pose.
    pub rest: Vec<Vec3>,
    /// Per point, the start of its (joint, weight) pairs in `weights` (one more entry than points).
    pub starts: Vec<u32>,
    pub weights: Vec<(u16, f32)>,
    pub displacers: Vec<Displacer>,
    /// Indices into [`Scene::morphs`]: every mesh drawn from these points.
    pub morphs: Vec<u32>,
    /// The joint matrices last posed (`Mⱼ·Bⱼ⁻¹`), so a still humanoid is not posed again.
    pub seen: Vec<Mat4>,
    /// A displacer's weight changed.
    pub dirty: bool,
}

/// A joint's node, its inverse bind matrix and its (point, weight) pairs.
pub type BoundJoint = (u32, Mat4, Vec<(u32, f32)>);

impl Skin {
    /// `rest`, with each point's (joint, weight) pairs, in point order.
    pub fn new(space: u32, rest: Vec<Vec3>, joints: Vec<BoundJoint>) -> Self {
        let mut per_point: Vec<Vec<(u16, f32)>> = vec![Vec::new(); rest.len()];
        let (mut nodes, mut binds) = (Vec::new(), Vec::new());
        for (j, (node, bind, influence)) in joints.into_iter().enumerate() {
            nodes.push(node);
            binds.push(bind.inverse());
            for (point, w) in influence {
                if let Some(slot) = per_point.get_mut(point as usize) {
                    slot.push((j as u16, w));
                }
            }
        }
        let mut starts = Vec::with_capacity(rest.len() + 1);
        let mut weights = Vec::new();
        for p in per_point {
            starts.push(weights.len() as u32);
            weights.extend(p);
        }
        starts.push(weights.len() as u32);
        Self { space, joints: nodes, bind_inverse: binds, rest, starts, weights, ..Default::default() }
    }

    /// The points for joint matrices `m` (each `Mⱼ·Bⱼ⁻¹`).
    pub fn pose(&self, m: &[Mat4]) -> Vec<Vec3> {
        let mut points = self.rest.clone();
        for d in &self.displacers {
            if d.weight == 0.0 {
                continue;
            }
            for (&i, &v) in d.indices.iter().zip(&d.displacements) {
                if let Some(p) = points.get_mut(i as usize) {
                    *p += v * d.weight;
                }
            }
        }
        for (i, p) in points.iter_mut().enumerate() {
            let (a, b) = (self.starts[i] as usize, self.starts[i + 1] as usize);
            let rest = *p;
            for &(j, w) in &self.weights[a..b] {
                *p += (m[j as usize].transform_point3(rest) - rest) * w;
            }
        }
        points
    }

    fn shifted(&self, nodes: u32, morphs: u32) -> Self {
        Self {
            space: self.space + nodes,
            joints: self.joints.iter().map(|j| j + nodes).collect(),
            morphs: self.morphs.iter().map(|m| m + morphs).collect(),
            ..self.clone()
        }
    }
}

/// What one motion channel sets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Channel {
    Position(usize),
    Rotation(usize),
    /// A channel this renderer does not know (its values are skipped).
    Other,
}

/// An HAnimMotion: frames of channel values played onto joints.
#[derive(Debug, Clone, PartialEq)]
pub struct Motion {
    /// Per joint group: its transform node (None for IGNORED or unknown names) and its channels.
    pub groups: Vec<(Option<u32>, Vec<Channel>)>,
    pub values: Vec<f32>,
    pub frames: usize,
    pub enabled: bool,
    pub looping: bool,
    pub frame_duration: f64,
    pub increment: i32,
    pub start_frame: usize,
    pub end_frame: usize,
    /// When the motion (re)started, in event time, and the frames `next` / `previous` / `frameIndex` added.
    pub started: f64,
    pub offset: i64,
    /// `enabled` became TRUE: restart at the next frame.
    pub restart: bool,
    /// The frame last applied.
    pub shown: Option<usize>,
    /// `frameIndex` as the file gives it (0 by default): what it reads before a frame is shown.
    pub index0: i32,
    /// `elapsedTime` last sent.
    pub elapsed: f64,
    /// `channelsEnabled`: one per channel, in `channels` order; a FALSE channel is not applied (missing ones are).
    pub channels_enabled: Vec<bool>,
}

impl Motion {
    /// From the node's `channels` and `joints` strings; `joint` finds a joint's node by name.
    pub fn new(channels: &str, joints: &str, values: Vec<f32>, joint: impl Fn(&str) -> Option<u32>) -> Self {
        let words = |s: &str| -> Vec<String> {
            s.split(|c: char| c.is_whitespace() || c == ',' || c == '"')
                .filter(|w| !w.is_empty())
                .map(str::to_owned)
                .collect()
        };
        let names = words(joints);
        let mut groups = Vec::new();
        let mut it = words(channels).into_iter();
        while let Some(count) = it.next() {
            let Ok(n) = count.parse::<usize>() else { continue };
            let chans: Vec<Channel> = it
                .by_ref()
                .take(n)
                .map(|c| {
                    let axis = match c.chars().next().map(|a| a.to_ascii_uppercase()) {
                        Some('X') => 0,
                        Some('Y') => 1,
                        Some('Z') => 2,
                        _ => return Channel::Other,
                    };
                    let c = c.to_ascii_lowercase();
                    if c.ends_with("position") {
                        Channel::Position(axis)
                    } else if c.ends_with("rotation") {
                        Channel::Rotation(axis)
                    } else {
                        Channel::Other
                    }
                })
                .collect();
            let name = names.get(groups.len()).map(String::as_str).unwrap_or("IGNORED");
            groups.push(((name != "IGNORED").then(|| joint(name)).flatten(), chans));
        }
        let width: usize = groups.iter().map(|(_, c)| c.len()).sum();
        let frames = values.len().checked_div(width).unwrap_or(0);
        Self {
            groups,
            values,
            frames,
            enabled: true,
            looping: false,
            frame_duration: 0.1,
            increment: 1,
            start_frame: 0,
            end_frame: frames.saturating_sub(1),
            started: crate::runtime::LOAD_TIME,
            offset: 0,
            restart: false,
            shown: None,
            index0: 0,
            elapsed: 0.0,
            channels_enabled: Vec::new(),
        }
    }

    /// The first and last frames played, and their order: `(lo, hi, forward)`.
    fn range(&self) -> (i64, i64, bool) {
        let last = self.frames.saturating_sub(1);
        let (start, end) = (self.start_frame.min(last) as i64, self.end_frame.min(last) as i64);
        (start.min(end), start.max(end), end >= start)
    }

    /// The frame to show at event time `now`.
    pub fn frame_at(&self, now: f64) -> usize {
        let last = self.frames.saturating_sub(1);
        let (start, end) = (self.start_frame.min(last) as i64, self.end_frame.min(last) as i64);
        let (lo, hi) = (start.min(end), start.max(end));
        let count = hi - lo + 1;
        let ticks = ((now - self.started) / self.frame_duration.max(1e-6)).floor().max(0.0) as i64;
        let step = ticks * i64::from(self.increment) + self.offset;
        let at = start - lo + step;
        let at = if self.looping { at.rem_euclid(count) } else { at.clamp(0, count - 1) };
        (lo + at) as usize
    }

    /// Each joint's (translation channels, rotation) in frame `f`.
    fn frame(&self, f: usize) -> Vec<(u32, [Option<f32>; 3], Option<Quat>)> {
        let width: usize = self.groups.iter().map(|(_, c)| c.len()).sum();
        let row = &self.values[f * width..(f + 1) * width];
        let mut k = 0;
        let mut out = Vec::new();
        for (node, chans) in &self.groups {
            let mut pos = [None; 3];
            let mut rot: Option<Quat> = None;
            for c in chans {
                let v = row[k];
                let on = self.channels_enabled.get(k).copied().unwrap_or(true);
                k += 1;
                if !on {
                    continue;
                }
                match c {
                    Channel::Position(a) => pos[*a] = Some(v),
                    Channel::Rotation(a) => {
                        let axis = [Vec3::X, Vec3::Y, Vec3::Z][*a];
                        // BVH order: the channels' rotations compose in the order listed.
                        rot = Some(rot.unwrap_or(Quat::IDENTITY) * Quat::from_axis_angle(axis, v));
                    }
                    Channel::Other => {}
                }
            }
            if let Some(n) = node {
                out.push((*n, pos, rot));
            }
        }
        out
    }

    fn shifted(&self, nodes: u32) -> Self {
        Self { groups: self.groups.iter().map(|(n, c)| (n.map(|n| n + nodes), c.clone())).collect(), ..self.clone() }
    }

    /// An event into the motion. True if it changes what is shown.
    pub fn receive(&mut self, field: &str, v: crate::runtime::Value) -> bool {
        match field {
            "enabled" => {
                if let Some(b) = v.boolean() {
                    self.restart |= b && !self.enabled;
                    self.enabled = b;
                }
            }
            "loop" => self.looping = v.boolean().unwrap_or(self.looping),
            // 26.3.4: one frame on (next) or back (previous) from startFrame towards endFrame, wrapping at the ends.
            "next" | "previous" if v.boolean() == Some(true) => {
                let (lo, hi, forward) = self.range();
                let count = hi - lo + 1;
                let at = self.shown.map_or(0, |s| s as i64 - lo);
                let dir = if (field == "next") == forward { 1 } else { -1 };
                self.offset += (at + dir).rem_euclid(count) - at;
            }
            "next" | "previous" => return false,
            "frameIndex" => {
                if let Some(i) = v.int() {
                    self.offset += i64::from(i) - self.shown.map_or(0, |s| s as i64);
                }
            }
            "frameDuration" => self.frame_duration = v.time().unwrap_or(self.frame_duration),
            "frameIncrement" => self.increment = v.int().unwrap_or(self.increment),
            "startFrame" => self.start_frame = v.int().map_or(self.start_frame, |i| i.max(0) as usize),
            "endFrame" => self.end_frame = v.int().map_or(self.end_frame, |i| i.max(0) as usize),
            _ => return false,
        }
        true
    }
}

/// A joint's rotation, scale and translation: what an HAnimPose sets and blends.
pub type JointValues = (Quat, Vec3, Vec3);

/// An HAnimPose (X3D 4.1): joint values for a humanoid, reached at once or over `transitionDuration`.
///
/// `commencePose` (or `set_startTime`) blends every named joint from where it is to the pose; `set_fraction`
/// sets the blend directly, from the pose the file loaded in (0) to this one (1); `resetAllJoints` puts every
/// joint of the humanoid back in the I pose (no rotation, unit scale, no translation). `isActive` brackets a
/// transition.
#[derive(Debug, Clone, PartialEq)]
pub struct Pose {
    /// The humanoid joints it names (transform nodes) and the values it gives each.
    pub targets: Vec<(u32, JointValues)>,
    /// Each target's values as the file loaded them (what `set_fraction 0` shows).
    pub rest: Vec<JointValues>,
    /// Every joint of the humanoid, for `resetAllJoints`.
    pub all_joints: Vec<u32>,
    pub enabled: bool,
    pub duration: f64,
    /// A transition asked for: start it at the next step (`commencePose`), or at this event time.
    pub pending: Option<Option<f64>>,
    /// The running transition: its start, and the joints' values then.
    pub running: Option<(f64, Vec<JointValues>)>,
    pub active: bool,
}

fn lerp(a: JointValues, b: JointValues, f: f32) -> JointValues {
    (a.0.slerp(b.0, f), a.1.lerp(b.1, f), a.2.lerp(b.2, f))
}

impl Pose {
    fn shifted(&self, nodes: u32) -> Self {
        Self {
            targets: self.targets.iter().map(|&(n, v)| (n + nodes, v)).collect(),
            all_joints: self.all_joints.iter().map(|n| n + nodes).collect(),
            ..self.clone()
        }
    }
}

impl Scene {
    fn joint_values(&self, node: u32) -> Option<JointValues> {
        match self.nodes.get(node as usize)?.local {
            crate::runtime::Local::Trs(t) => Some((t.rotation, t.scale, t.translation)),
            _ => None,
        }
    }

    fn set_joint(&mut self, node: u32, (r, s, t): JointValues) -> bool {
        match self.nodes.get_mut(node as usize).map(|n| &mut n.local) {
            Some(crate::runtime::Local::Trs(trs)) => {
                (trs.rotation, trs.scale, trs.translation) = (r, s, t);
                true
            }
            _ => false,
        }
    }

    /// Set pose `i`'s joints `f` of the way from `from` to the pose. True if a joint moved.
    fn blend_pose(&mut self, i: usize, from: &[JointValues], f: f32) -> bool {
        let targets = self.poses[i].targets.clone();
        let mut moved = false;
        for (k, (node, to)) in targets.into_iter().enumerate() {
            moved |= self.set_joint(node, lerp(from[k], to, f));
        }
        moved
    }

    /// An event into HAnimPose `i`. True if joints moved now.
    pub(crate) fn pose_event(&mut self, i: usize, field: &str, v: crate::runtime::Value) -> bool {
        let Some(p) = self.poses.get_mut(i) else { return false };
        match field {
            "enabled" => p.enabled = v.boolean().unwrap_or(p.enabled),
            "transitionDuration" => p.duration = v.time().unwrap_or(p.duration).max(0.0),
            "commencePose" if p.enabled && v.boolean() == Some(true) => p.pending = Some(None),
            "startTime" if p.enabled => p.pending = v.time().map(Some),
            "fraction" if p.enabled => {
                let Some(f) = v.float() else { return false };
                let rest = p.rest.clone();
                return self.blend_pose(i, &rest, f.clamp(0.0, 1.0));
            }
            "resetAllJoints" if v.boolean() == Some(true) => {
                let joints = p.all_joints.clone();
                let mut moved = false;
                for j in joints {
                    moved |= self.set_joint(j, (Quat::IDENTITY, Vec3::ONE, Vec3::ZERO));
                }
                return moved;
            }
            _ => {}
        }
        false
    }

    /// Run each HAnimPose's transition at event time `now`: (a joint moved, isActive events by pose index).
    pub(crate) fn step_poses(&mut self, now: f64) -> (bool, Vec<(usize, bool)>) {
        let mut moved = false;
        let mut events = Vec::new();
        for i in 0..self.poses.len() {
            if let Some(start) = self.poses[i].pending.take() {
                let from: Vec<JointValues> =
                    self.poses[i].targets.iter().map(|&(n, to)| self.joint_values(n).unwrap_or(to)).collect();
                self.poses[i].running = Some((start.unwrap_or(now), from));
            }
            let Some((start, from)) = self.poses[i].running.clone() else { continue };
            if now < start {
                continue;
            }
            let d = self.poses[i].duration;
            let f = if d > 0.0 { ((now - start) / d).clamp(0.0, 1.0) } else { 1.0 };
            if !self.poses[i].active {
                self.poses[i].active = true;
                events.push((i, true));
            }
            moved |= self.blend_pose(i, &from, f as f32);
            if f >= 1.0 {
                self.poses[i].running = None;
                self.poses[i].active = false;
                events.push((i, false));
            }
        }
        (moved, events)
    }

    /// Pose every skin whose joints moved since it was last posed (or whose displacers changed). True if any
    /// mesh changed.
    pub fn pose_skins(&mut self) -> bool {
        let mut changed = false;
        for s in 0..self.skins.len() {
            let skin = &self.skins[s];
            let inv = self.nodes[skin.space as usize].world.inverse();
            let m: Vec<Mat4> = (skin.joints.iter().zip(&skin.bind_inverse))
                .map(|(&j, b)| inv * self.nodes[j as usize].world * *b)
                .collect();
            let same = skin.seen.len() == m.len() && skin.seen.iter().zip(&m).all(|(a, b)| a.abs_diff_eq(*b, 1e-6));
            if same && !skin.dirty {
                continue;
            }
            let points = skin.pose(&m);
            let skin = &mut self.skins[s];
            skin.seen = m;
            skin.dirty = false;
            for &k in &skin.morphs {
                if let Some(morph) = self.morphs.get_mut(k as usize) {
                    changed |= morph.set_points(&points);
                }
            }
        }
        changed
    }

    /// Show each enabled HAnimMotion's frame for event time `now` on its joints. Returns whether a joint
    /// moved, and the events the motions send (26.3.4): `frameIndex` for each new frame, and `elapsedTime` (the
    /// time since activation) when playback moved it on.
    pub fn step_motions(&mut self, now: f64) -> (bool, Vec<(usize, &'static str, crate::runtime::Value)>) {
        use crate::runtime::Value;
        let mut moved = false;
        let mut events = Vec::new();
        for i in 0..self.motions.len() {
            let m = &mut self.motions[i];
            if m.restart {
                (m.started, m.offset, m.restart) = (now, 0, false);
            }
            if !m.enabled || m.frames == 0 {
                continue;
            }
            let f = m.frame_at(now);
            if m.shown == Some(f) {
                continue;
            }
            if m.shown.is_some() && m.increment != 0 {
                m.elapsed = now - m.started;
                events.push((i, "elapsedTime", Value::Time(m.elapsed)));
            }
            m.shown = Some(f);
            events.push((i, "frameIndex", Value::Int(f as i32)));
            for (node, pos, rot) in self.motions[i].frame(f) {
                let Some(crate::runtime::Local::Trs(trs)) = self.nodes.get_mut(node as usize).map(|n| &mut n.local)
                else {
                    continue;
                };
                for (a, p) in pos.iter().enumerate() {
                    if let Some(p) = p {
                        trs.translation[a] = *p;
                    }
                }
                if let Some(r) = rot {
                    trs.rotation = r;
                }
                moved = true;
            }
        }
        (moved, events)
    }

    /// Splice a child scene's skins and motions in (see [`Scene::splice`]).
    pub(crate) fn absorb_hanim(&mut self, child: &Scene, nodes: u32, morphs: u32) {
        self.skins.extend(child.skins.iter().map(|s| s.shifted(nodes, morphs)));
        self.motions.extend(child.motions.iter().map(|m| m.shifted(nodes)));
        self.poses.extend(child.poses.iter().map(|p| p.shifted(nodes)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_half_weighted_point_moves_half_way() {
        let skin = Skin::new(0, vec![Vec3::X, Vec3::Y], vec![(1, Mat4::IDENTITY, vec![(0, 1.0), (1, 0.5)])]);
        let p = skin.pose(&[Mat4::from_translation(Vec3::Z)]);
        assert_eq!(p, vec![Vec3::new(1.0, 0.0, 1.0), Vec3::new(0.0, 1.0, 0.5)]);
    }

    #[test]
    fn motion_frames_step_and_loop() {
        let mut m = Motion::new("1 Xrotation", "a", vec![0.0, 1.0, 2.0], |_| Some(7));
        assert_eq!(m.frames, 3);
        let t0 = crate::runtime::LOAD_TIME;
        assert_eq!(m.frame_at(t0 + 0.25), 2);
        assert_eq!(m.frame_at(t0 + 0.35), 2, "a one-shot motion stops on its last frame");
        m.looping = true;
        assert_eq!(m.frame_at(t0 + 0.35), 0);
        let (node, _, rot) = m.frame(1)[0];
        assert_eq!(node, 7);
        assert!(rot.unwrap().abs_diff_eq(Quat::from_rotation_x(1.0), 1e-6));
    }
}
