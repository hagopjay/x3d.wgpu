//! X3D NavigationInfo `WALK` and `FLY` (19775-1 23.3.4): a first-person viewer that moves at
//! `speed`, stops `avatarSize[0]` short of walls, and (walking) keeps its eye `avatarSize[1]` above
//! the ground, stepping up ledges no higher than `avatarSize[2]` and falling under gravity.
//! Walls and ground are whatever [`Scene::pick`] hits.

use glam::Vec3;

use crate::Scene;

/// The first NavigationInfo's fields that move the viewer.
#[derive(Debug, Clone, PartialEq)]
pub struct Navigation {
    /// `type`, upper case (`"EXAMINE" "ANY"` when absent).
    pub types: Vec<String>,
    /// Metres per second.
    pub speed: f32,
    /// Collision radius, eye height, the highest step the walker climbs.
    pub avatar: [f32; 3],
}

impl Default for Navigation {
    fn default() -> Self {
        Self { types: vec!["EXAMINE".into(), "ANY".into()], speed: 1.0, avatar: [0.25, 1.6, 0.75] }
    }
}

/// How the viewer moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Orbit around a point (the default; also LOOKAT and NONE here).
    Examine,
    Walk,
    Fly,
}

impl Navigation {
    /// The first of `type` this viewer has.
    pub fn mode(&self) -> Mode {
        self.types
            .iter()
            .find_map(|t| match t.as_str() {
                "WALK" => Some(Mode::Walk),
                "FLY" => Some(Mode::Fly),
                "EXAMINE" | "ANY" | "LOOKAT" | "NONE" => Some(Mode::Examine),
                _ => None,
            })
            .unwrap_or(Mode::Examine)
    }
}

/// Gravity while walking, m/s².
pub const GRAVITY: f32 = 9.81;

/// Held keys: each −1, 0 or 1 (or anything between, from a stick).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Steer {
    pub forward: f32,
    pub right: f32,
    /// Flying only: up the world's Y.
    pub up: f32,
    /// Radians per second to turn left (+) or right.
    pub turn: f32,
}

/// A first-person viewer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Walker {
    pub eye: Vec3,
    /// Heading in radians around +Y; 0 looks down −Z.
    pub yaw: f32,
    /// Radians up from the horizon.
    pub pitch: f32,
    pub mode: Mode,
    /// Falling speed now (m/s, walking).
    pub fall: f32,
}

/// What one [`Walker::step`] did.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Stepped {
    /// A wall stopped (part of) the move.
    pub blocked: bool,
    /// Standing on something (walking).
    pub grounded: bool,
}

impl Walker {
    /// Standing at `eye`, looking along `forward`.
    pub fn new(eye: Vec3, forward: Vec3, mode: Mode) -> Self {
        let f = forward.normalize_or(Vec3::NEG_Z);
        Self { eye, yaw: (-f.x).atan2(-f.z), pitch: f.y.clamp(-1.0, 1.0).asin(), mode, fall: 0.0 }
    }

    /// Where it looks.
    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(-cp * sy, sp, -cp * cy)
    }

    /// Turn the view: `dx`, `dy` in radians (right, up).
    pub fn look(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx;
        self.pitch = (self.pitch + dy).clamp(-1.55, 1.55);
    }

    /// Move for `dt` seconds by `steer` through `scene` (its NavigationInfo's speed and avatar).
    pub fn step(&mut self, scene: &Scene, steer: Steer, dt: f32) -> Stepped {
        let nav = &scene.navigation;
        let [radius, height, climb] = nav.avatar;
        let mut out = Stepped::default();
        self.yaw += steer.turn * dt;
        // Walking moves along the ground; flying along the view (and up the world's Y).
        let (ahead, right) = match self.mode {
            Mode::Walk => {
                let f = Vec3::new(-self.yaw.sin(), 0.0, -self.yaw.cos());
                (f, Vec3::new(-f.z, 0.0, f.x))
            }
            _ => {
                let f = self.forward();
                (f, f.cross(Vec3::Y).normalize_or(Vec3::X))
            }
        };
        let up = if self.mode == Mode::Fly { Vec3::Y * steer.up } else { Vec3::ZERO };
        let wish = (ahead * steer.forward + right * steer.right + up).clamp_length_max(1.0) * nav.speed * dt;
        if wish.length_squared() > 0.0 {
            out.blocked = self.slide(scene, wish, radius, if self.mode == Mode::Walk { height - climb } else { 0.0 });
        }
        if self.mode == Mode::Walk {
            out.grounded = self.settle(scene, height, climb, dt);
        }
        out
    }

    /// Move by `wish`, stopping `radius` short of what the eye (and, walking, the knee: `knee`
    /// below it) would run into; the rest of the move slides along the wall. True if blocked.
    fn slide(&mut self, scene: &Scene, wish: Vec3, radius: f32, knee: f32) -> bool {
        let mut left = wish;
        let mut blocked = false;
        for _ in 0..2 {
            let len = left.length();
            if len < 1e-7 {
                break;
            }
            let dir = left / len;
            let hit = [0.0, knee]
                .into_iter()
                .filter_map(|drop| scene.pick(self.eye - Vec3::Y * drop, dir))
                .min_by(|a, b| a.distance.total_cmp(&b.distance));
            // Stay `radius` from the wall's plane, not along the ray: a glancing ray stops later.
            let cos = dir.dot(-hit_normal(hit.as_ref(), knee)).max(0.2);
            let hit = hit.filter(|h| h.distance < len + radius / cos);
            let Some(hit) = hit else {
                self.eye += left;
                break;
            };
            blocked = true;
            let free = (hit.distance - radius / cos).max(0.0);
            self.eye += dir * free;
            // What was left, along the wall (keeping its own up and down when walking).
            let rest = dir * (len - free);
            let n = hit_normal(Some(&hit), knee);
            left = rest - n * rest.dot(n);
        }
        blocked
    }

    /// Keep the eye `height` above the ground below it: climb steps up to `climb`, fall otherwise.
    /// True if standing.
    fn settle(&mut self, scene: &Scene, height: f32, climb: f32, dt: f32) -> bool {
        // Look down from the highest step we may climb onto.
        let from = self.eye + Vec3::Y * climb;
        let Some(ground) = scene.pick(from, Vec3::NEG_Y) else {
            // Nothing below: hover (a scene without a floor would fall forever).
            self.fall = 0.0;
            return false;
        };
        let target = ground.point.y + height;
        if target >= self.eye.y - 1e-4 {
            self.eye.y = target;
            self.fall = 0.0;
            return true;
        }
        self.fall += GRAVITY * dt;
        let drop = (self.fall * dt).min(self.eye.y - target);
        self.eye.y -= drop;
        let landed = (self.eye.y - target).abs() < 1e-4;
        if landed {
            self.fall = 0.0;
        }
        landed
    }
}

/// A wall's normal; walking (`knee` > 0), only its level part, so sliding never climbs or digs.
fn hit_normal(hit: Option<&crate::pointer::Hit>, knee: f32) -> Vec3 {
    let Some(h) = hit else { return Vec3::ZERO };
    let mut n = h.normal;
    if knee > 0.0 {
        n.y = 0.0;
    }
    n.normalize_or(Vec3::ZERO)
}
