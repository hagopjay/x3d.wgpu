//! Sample the event graph at exact times, with no GPU: what `x3d-view
//! behaviour` prints for the cross-engine behaviour judge.
//!
//! 🎨 **A virtual clock.** A browser samples its animation whenever a frame
//! happens to be drawn, so two runs never see the same instants. Here the
//! clock is a number we choose: sample `k` is taken at exactly `k · dt`
//! seconds after loading, and a click lands at exactly the time it is given.
//! The same inputs always give the same recording, to the bit.

use glam::{Quat, Vec3};

use crate::Scene;
use crate::runtime::{AnimNode, Local, Target};

/// One thing to read after every sample.
#[derive(Debug, Clone, PartialEq)]
pub enum Probe {
    /// A Transform's translation, rotation and scale.
    Transform { def: String },
    /// A material: `[r, g, b, 1 − transparency]` of its base colour (Material
    /// diffuseColor, PhysicalMaterial baseColor, UnlitMaterial emissiveColor),
    /// or with `emissive` its `[r, g, b]` emissiveColor.
    Material { def: String, emissive: bool, unlit: bool },
    /// Is child `child` of Switch `def` shown: `whichChoice == child`, and the
    /// child's own `visible` (`child_visible`, which no event changes here).
    SwitchChild { def: String, child: i32, child_visible: bool },
    /// X3D 4 `visible` of node `def`.
    Visible { def: String },
}

/// What a probe read.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reading {
    Trs {
        translation: Vec3,
        rotation: Quat,
        scale: Vec3,
    },
    /// Colour components, or one 0/1 for visibility.
    Value([f32; 4], usize),
}

impl Reading {
    /// The value components of a `Value` reading.
    pub fn values(&self) -> &[f32] {
        match self {
            Reading::Value(v, n) => &v[..*n],
            Reading::Trs { .. } => &[],
        }
    }
}

impl Probe {
    /// Read it from the scene as it is now; `None` when the scene has no
    /// event-graph node of that DEF and kind (no ROUTE writes to it).
    pub fn read(&self, scene: &Scene) -> Option<Reading> {
        self.read_at(scene.anim_node(self.def())?, scene)
    }

    /// The DEF it watches.
    pub fn def(&self) -> &str {
        match self {
            Probe::Transform { def }
            | Probe::Material { def, .. }
            | Probe::SwitchChild { def, .. }
            | Probe::Visible { def } => def,
        }
    }

    /// [`Probe::read`] with the node already looked up (per-frame readers keep its index).
    pub fn read_at(&self, node: &AnimNode, scene: &Scene) -> Option<Reading> {
        match self {
            Probe::Transform { .. } => {
                let AnimNode::Target(Target::Transform { nodes, .. }) = node else {
                    return None;
                };
                let Local::Trs(t) = scene.nodes.get(*nodes.first()? as usize)?.local else {
                    return None;
                };
                Some(Reading::Trs { translation: t.translation, rotation: t.rotation, scale: t.scale })
            }
            Probe::Material { emissive, unlit, .. } => {
                let AnimNode::Target(Target::Material(ids)) = node else {
                    return None;
                };
                let m = scene.materials.get(*ids.first()? as usize)?;
                Some(if *emissive {
                    Reading::Value(m.emissive.extend(0.0).to_array(), 3)
                } else {
                    let c = if *unlit { m.emissive } else { m.diffuse };
                    Reading::Value(c.extend(1.0 - m.transparency).to_array(), 4)
                })
            }
            Probe::SwitchChild { child, child_visible, .. } => {
                let AnimNode::Target(Target::Switch(ids)) = node else {
                    return None;
                };
                let shown = *child_visible && *scene.switches.get(*ids.first()? as usize)? == *child;
                Some(Reading::Value([f32::from(u8::from(shown)), 0.0, 0.0, 0.0], 1))
            }
            Probe::Visible { .. } => {
                let (AnimNode::Target(Target::Transform { visible: ids, .. }) | AnimNode::Target(Target::Visible(ids))) =
                    node
                else {
                    return None;
                };
                let shown = *scene.switches.get(*ids.first()? as usize)? == 0;
                Some(Reading::Value([f32::from(u8::from(shown)), 0.0, 0.0, 0.0], 1))
            }
        }
    }
}

/// A click on the geometry of the node `DEF`ed `group`, `at` seconds after loading.
#[derive(Debug, Clone, PartialEq)]
pub struct Click {
    pub group: String,
    pub at: f64,
}

/// A click as it was delivered.
#[derive(Debug, Clone, PartialEq)]
pub struct Delivered {
    pub group: String,
    pub at: f64,
    /// The TouchSensors it reached (event-graph indices); empty = none senses that group.
    pub sensors: Vec<u32>,
}

/// Every probe at every sample time.
#[derive(Debug, Clone, PartialEq)]
pub struct Recording {
    /// Seconds after loading.
    pub times: Vec<f64>,
    /// `rows[k][p]`: probe `p` at `times[k]`.
    pub rows: Vec<Vec<Option<Reading>>>,
    pub clicks: Vec<Delivered>,
}

/// Run `scene` from load to `duration` seconds, sampling every probe at
/// `0, dt, 2·dt, …` and delivering each click at its own exact time (before
/// any sample at or after it). Panics if `dt` is not positive.
pub fn record(scene: &mut Scene, probes: &[Probe], clicks: &[Click], duration: f64, dt: f64) -> Recording {
    record_with(scene, probes, clicks, duration, dt, &mut |s, t| {
        s.advance(t);
    })
}

/// [`record`] where the caller advances the scene to each sample time: to run its Scripts, or to say where
/// the viewer is.
pub fn record_with(
    scene: &mut Scene,
    probes: &[Probe],
    clicks: &[Click],
    duration: f64,
    dt: f64,
    advance: &mut dyn FnMut(&mut Scene, f64),
) -> Recording {
    assert!(dt > 0.0, "dt must be positive");
    let mut pending: Vec<&Click> = clicks.iter().collect();
    pending.sort_by(|a, b| a.at.total_cmp(&b.at));
    let mut pending = pending.into_iter().peekable();
    let mut out = Recording { times: Vec::new(), rows: Vec::new(), clicks: Vec::new() };
    // 🦀 `k as f64 * dt`, not `t += dt`: no rounding error builds up.
    let steps = (duration / dt + 1e-9).floor() as usize;
    for k in 0..=steps {
        let t = k as f64 * dt;
        while let Some(c) = pending.next_if(|c| c.at <= t) {
            let sensors = scene.touch_sensors(&c.group);
            scene.click(&sensors, c.at);
            out.clicks.push(Delivered { group: c.group.clone(), at: c.at, sensors });
        }
        advance(scene, t);
        out.times.push(t);
        out.rows.push(probes.iter().map(|p| p.read(scene)).collect());
    }
    // Clicks after the last sample still count as delivered (nothing reads them).
    for c in pending {
        out.clicks.push(Delivered { group: c.group.clone(), at: c.at, sensors: scene.touch_sensors(&c.group) });
    }
    out
}
