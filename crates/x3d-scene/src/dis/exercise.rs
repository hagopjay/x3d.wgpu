//! A scripted DIS exercise: 31 invented tracks (air, sea and land, every dead-reckoning algorithm) that are a
//! pure function of time, so a receiver can compute the truth for the same instant and measure its own
//! dead-reckoning error. `x3d-view dis-send` puts it on the network; the tests and the scope scene use it too.
//!
//! Ported from the live DIS demo's `dis-exercise.js` (v1's four platforms) and Nightwatch's 27 generated
//! tracks, with one change: senders speak by the IEEE 1278.1 thresholds (1 m, 3°) with a 5 s heartbeat,
//! instead of at a fixed rate.

use super::codec::{self, EntityId, EntityState, EntityType, Euler, Pdu};
use super::dr::{self, drm};
use super::runtime::Frame;
use glam::{DMat3, DVec3, Vec3};

/// Where the exercise happens: an arbitrary point of the Pacific (36.6 N, 122.5 W).
pub const ORIGIN: (f64, f64, f64) = (36.6, -122.5, 0.0);
const G: f64 = 9.80665;

fn smooth(x: f64) -> f64 {
    let c = x.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}

/// How a track moves: east, north, up in metres, plus roll and pitch added to the flight path's.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Path {
    /// 2 km straights joined by 600 m turns, 100 m/s, 600 m up, banked in the turns.
    Racetrack,
    Circle {
        centre: (f64, f64),
        radius: f64,
        speed: f64,
        height: f64,
        roll: f64,
        pitch: f64,
    },
    /// A figure of eight.
    Helo,
    /// Nightwatch's generated tracks.
    Orbit {
        phase: f64,
        centre: (f64, f64),
        radius: f64,
        speed: f64,
        height: f64,
        air: bool,
    },
}

impl Path {
    /// (east, north, up), roll, extra pitch.
    fn at(&self, t: f64) -> (DVec3, f64, f64) {
        match *self {
            Path::Racetrack => {
                let (l, r, speed, height) = (2000.0, 600.0, 100.0, 600.0);
                let arc = std::f64::consts::PI * r;
                let perimeter = 2.0 * l + 2.0 * arc;
                let bank = (speed * speed / (r * G)).atan();
                let s = (speed * t).rem_euclid(perimeter);
                let ramp = 150.0;
                let (e, n, roll) = if s < l {
                    (r, -l / 2.0 + s, 0.0)
                } else if s < l + arc {
                    let a = (s - l) / r;
                    (r * a.cos(), l / 2.0 + r * a.sin(), -bank * smooth((s - l) / ramp) * smooth((l + arc - s) / ramp))
                } else if s < 2.0 * l + arc {
                    (-r, l / 2.0 - (s - l - arc), 0.0)
                } else {
                    let a = (s - 2.0 * l - arc) / r;
                    let roll = -bank * smooth((s - 2.0 * l - arc) / ramp) * smooth((perimeter - s) / ramp);
                    (-r * a.cos(), -l / 2.0 - r * a.sin(), roll)
                };
                (DVec3::new(e, n, height), roll, 0.0)
            }
            Path::Circle { centre, radius, speed, height, roll, pitch } => {
                let a = speed * t / radius;
                (
                    DVec3::new(centre.0 + radius * a.sin(), centre.1 + radius * a.cos(), height),
                    roll * (0.7 * t).sin(),
                    pitch * (0.5 * t).sin(),
                )
            }
            Path::Helo => {
                let w = std::f64::consts::TAU / 80.0;
                (
                    DVec3::new(
                        -300.0 + 700.0 * (w * t).sin(),
                        1900.0 + 350.0 * (2.0 * w * t).sin(),
                        260.0 + 40.0 * (3.0 * w * t).sin(),
                    ),
                    0.0,
                    0.0,
                )
            }
            Path::Orbit { phase, centre, radius, speed, height, air } => {
                let a = phase + speed * t / radius;
                let drift = 55.0 * (t * 0.021 + phase).sin();
                let up = height + if air { 18.0 * (t * 0.37 + phase).sin() } else { 0.0 };
                let roll = if air { 0.12 * a.sin() } else { 0.0 };
                let pitch = if air { 0.035 * (t * 0.23 + phase).sin() } else { 0.0 };
                (DVec3::new(centre.0 + radius * a.sin() + drift, centre.1 + radius * a.cos(), up), roll, pitch)
            }
        }
    }
}

/// One invented platform.
#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    pub entity: u16,
    pub marking: String,
    pub entity_type: EntityType,
    pub force: u8,
    pub algorithm: u8,
    /// Ships and vehicles keep level (no pitch from climbing).
    pub level: bool,
    /// Sends only during [from, to) of each `cycle` seconds, then goes silent (so receivers time it out).
    pub window: Option<(f64, f64, f64)>,
    path: Path,
}

/// The true state of a track: what a perfect sender would put in a PDU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Truth {
    pub location: DVec3,
    pub world_to_body: DMat3,
    pub velocity: DVec3,
    pub acceleration: DVec3,
    pub velocity_body: DVec3,
    pub acceleration_body: DVec3,
    pub angular_velocity: DVec3,
}

impl Truth {
    /// The dead-reckoning state a PDU with `algorithm` carries.
    pub fn state(&self, algorithm: u8) -> dr::State {
        let body = dr::uses_body(algorithm);
        dr::State {
            algorithm,
            location: self.location,
            velocity: if algorithm == drm::STATIC {
                DVec3::ZERO
            } else if body {
                self.velocity_body
            } else {
                self.velocity
            },
            acceleration: if body { self.acceleration_body } else { self.acceleration },
            angular_velocity: self.angular_velocity,
            orientation: self.world_to_body,
        }
    }
}

/// The exercise.
#[derive(Debug, Clone, PartialEq)]
pub struct Exercise {
    pub frame: Frame,
    pub tracks: Vec<Track>,
    pub exercise: u8,
    pub site: u16,
    pub application: u16,
}

impl Default for Exercise {
    fn default() -> Self {
        Self::standard()
    }
}

fn ty(kind: u8, domain: u8, country: u16, category: u8) -> EntityType {
    EntityType { kind, domain, country, category, ..Default::default() }
}

impl Exercise {
    /// The 31 tracks: KITE 01, ROVER 02, CUTTER 03, HAWK 04 and 27 generated ones (entities 5–8, 10–32).
    pub fn standard() -> Self {
        let mut tracks = vec![
            Track {
                entity: 1,
                marking: "KITE 01".into(),
                entity_type: ty(1, 2, 225, 1),
                force: 1,
                algorithm: drm::RVW,
                level: false,
                window: None,
                path: Path::Racetrack,
            },
            Track {
                entity: 2,
                marking: "ROVER 02".into(),
                entity_type: ty(1, 1, 225, 1),
                force: 1,
                algorithm: drm::FPW,
                level: true,
                window: None,
                path: Path::Circle {
                    centre: (-1400.0, -600.0),
                    radius: 250.0,
                    speed: 12.0,
                    height: 6.0,
                    roll: 0.0,
                    pitch: 0.0,
                },
            },
            Track {
                entity: 3,
                marking: "CUTTER 03".into(),
                entity_type: ty(1, 3, 225, 6),
                force: 1,
                algorithm: drm::RPB,
                level: true,
                window: None,
                path: Path::Circle {
                    centre: (1500.0, -500.0),
                    radius: 900.0,
                    speed: -9.0,
                    height: 0.0,
                    roll: 0.08,
                    pitch: 0.03,
                },
            },
            Track {
                entity: 4,
                marking: "HAWK 04".into(),
                entity_type: ty(1, 2, 225, 21),
                force: 1,
                algorithm: drm::FVW,
                level: false,
                window: Some((80.0, 0.0, 48.0)),
                path: Path::Helo,
            },
        ];
        let names = [
            ["SWIFT", "SPECTER", "NOMAD", "LANCER", "WRAITH", "ORBIT"],
            ["TIDAL", "NEREID", "MERIDIAN", "PELICAN", "SABLE", "MARLIN"],
            ["MULE", "BADGER", "CINDER", "ATLAS", "MOTIVE", "PIVOT"],
        ];
        for i in 0..27u16 {
            let id = if i < 4 { i + 5 } else { i + 6 };
            let fi = f64::from(i);
            let group = usize::from(i % 3);
            let radius = 220.0 + f64::from(i % 5) * 115.0;
            let speed = [18.0, 9.0, 34.0][group] * (0.72 + f64::from(i % 4) * 0.11);
            let centre = [(-1350.0, 650.0), (1250.0, 850.0), (150.0, -1150.0)][group];
            let height = match group {
                0 => 160.0 + f64::from(i % 6) * 95.0,
                1 => 0.0,
                _ => 8.0 + f64::from(i % 3) * 2.0,
            };
            let domain = [2, 3, 1][group];
            let category = match group {
                0 if i % 2 == 1 => 21,
                0 => 1,
                1 => 6,
                _ => 1,
            };
            tracks.push(Track {
                entity: id,
                marking: format!("{} {id:02}", names[group][usize::from(i) % 6]),
                entity_type: ty(1, domain, 0, category),
                force: [2, 3, 1][group],
                algorithm: (i % 9) as u8 + 1,
                level: group != 0,
                window: None,
                path: Path::Orbit { phase: fi * 2.399_963_229_728_653, centre, radius, speed, height, air: group == 0 },
            });
        }
        let (lat, lon, h) = ORIGIN;
        Self { frame: Frame::local(lat, lon, h), tracks, exercise: 1, site: 1, application: 1 }
    }

    /// Whether track `i` is sending at `t`.
    pub fn is_active(&self, i: usize, t: f64) -> bool {
        match self.tracks[i].window {
            None => true,
            Some((cycle, from, to)) => {
                let tau = t.rem_euclid(cycle);
                tau >= from && tau < to
            }
        }
    }

    /// Position (geocentric), attitude and their rates for track `i` at `t`, by central differences.
    pub fn truth(&self, i: usize, t: f64) -> Truth {
        let track = &self.tracks[i];
        let h = 0.01;
        // ENU metres → scene (x east, y up, z south) → geocentric.
        let scene = |p: DVec3| DVec3::new(p.x, p.z, -p.y);
        let at = |x: f64| track.path.at(x);
        let world = |x: f64| self.frame.to_world(scene(at(x).0));
        let attitude = |x: f64| -> DMat3 {
            let (p0, roll, pitch_add) = at(x);
            let (pa, pb) = (at(x - h).0, at(x + h).0);
            let v = (pb - pa) / (2.0 * h);
            let heading = v.x.atan2(v.y); // from north, clockwise
            let climb = if track.level { 0.0 } else { v.z.atan2(v.x.hypot(v.y)) };
            let _ = p0;
            // NED → body, then world → NED.
            let ned_to_body = dr::euler_to_matrix(heading, climb + pitch_add, roll);
            let world_to_ned = self.world_to_ned();
            ned_to_body * world_to_ned
        };
        let location = world(t);
        let (wm, wp) = (world(t - h), world(t + h));
        let velocity = (wp - wm) / (2.0 * h);
        let acceleration = (wp - 2.0 * location + wm) / (h * h);
        let r = attitude(t);
        let (rm, rp) = (attitude(t - h), attitude(t + h));
        // Ṙ = −W R, so W = −Ṙ Rᵀ (W the skew matrix of the body angular velocity).
        let w = (rp - rm) * (-1.0 / (2.0 * h)) * r.transpose();
        let angular_velocity = DVec3::new(
            (w.y_axis.z - w.z_axis.y) / 2.0,
            (w.z_axis.x - w.x_axis.z) / 2.0,
            (w.x_axis.y - w.y_axis.x) / 2.0,
        );
        let vb = |x: f64| attitude(x) * ((world(x + h) - world(x - h)) / (2.0 * h));
        let velocity_body = r * velocity;
        let acceleration_body = (vb(t + h) - vb(t - h)) / (2.0 * h);
        Truth { location, world_to_body: r, velocity, acceleration, velocity_body, acceleration_body, angular_velocity }
    }

    /// Geocentric → north, east, down at the origin.
    pub(super) fn world_to_ned(&self) -> DMat3 {
        // Scene axes are east, up, south: north = −z, east = x, down = −y.
        let rot = self.frame.0.rotate;
        let east = rot.transpose() * DVec3::X;
        let up = rot.transpose() * DVec3::Y;
        let south = rot.transpose() * DVec3::Z;
        dr::rows([-south.x, -south.y, -south.z, east.x, east.y, east.z, -up.x, -up.y, -up.z])
    }

    /// The Entity State PDU track `i` sends at `t`.
    pub fn entity_state(&self, i: usize, t: f64) -> EntityState {
        let track = &self.tracks[i];
        let truth = self.truth(i, t);
        let s = truth.state(track.algorithm);
        let (psi, theta, phi) = dr::matrix_to_euler(truth.world_to_body);
        let mut es = EntityState {
            header: codec::Header::new(
                codec::pdu_type::ENTITY_STATE,
                self.exercise,
                codec::seconds_to_timestamp(t.rem_euclid(3600.0), true),
            ),
            id: EntityId { site: self.site, application: self.application, entity: track.entity },
            force: track.force,
            entity_type: track.entity_type,
            alternative_type: track.entity_type,
            linear_velocity: s.velocity.as_vec3(),
            location: s.location,
            orientation: Euler { psi: psi as f32, theta: theta as f32, phi: phi as f32 },
            marking_charset: 1,
            marking: track.marking.clone(),
            ..Default::default()
        };
        es.dead_reckoning.algorithm = track.algorithm;
        es.dead_reckoning.linear_acceleration = s.acceleration.as_vec3();
        es.dead_reckoning.angular_velocity = s.angular_velocity.as_vec3();
        es
    }
}

/// Sends an exercise by the thresholds: each track speaks when a receiver's dead reckoning from its last PDU
/// would be off by more than 1 m or 3°, and at least every `heartbeat` seconds.
#[derive(Debug, Clone)]
pub struct Sender {
    pub exercise: Exercise,
    pub heartbeat: f64,
    pub threshold_metres: f64,
    pub threshold_radians: f64,
    /// Instead of thresholds, every track at this rate (Hz).
    pub fixed_rate: Option<f64>,
    last: Vec<Option<(dr::State, f64)>>,
}

impl Sender {
    pub fn new(exercise: Exercise) -> Self {
        let n = exercise.tracks.len();
        Self {
            exercise,
            heartbeat: 5.0,
            threshold_metres: 1.0,
            threshold_radians: 3f64.to_radians(),
            fixed_rate: None,
            last: vec![None; n],
        }
    }

    /// The PDUs due at `t` (a time on the sender's clock: seconds since 1970 for real traffic).
    pub fn step(&mut self, t: f64) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        for i in 0..self.exercise.tracks.len() {
            if !self.exercise.is_active(i, t) {
                self.last[i] = None;
                continue;
            }
            let due = match (&self.last[i], self.fixed_rate) {
                (None, _) => true,
                (Some((_, at)), Some(hz)) => t - at >= 1.0 / hz.max(1e-3),
                (Some((s, at)), None) => {
                    let truth = self.exercise.truth(i, t);
                    let g = dr::extrapolate(s, t - at);
                    t - at >= self.heartbeat
                        || g.location.distance(truth.location) > self.threshold_metres
                        || dr::angle_between(g.orientation, truth.world_to_body) > self.threshold_radians
                }
            };
            if due {
                let es = self.exercise.entity_state(i, t);
                // What receivers will reckon from: the PDU as it travels.
                let o = es.orientation;
                let state = dr::State {
                    algorithm: es.dead_reckoning.algorithm,
                    location: es.location,
                    velocity: es.linear_velocity.as_dvec3(),
                    acceleration: es.dead_reckoning.linear_acceleration.as_dvec3(),
                    angular_velocity: es.dead_reckoning.angular_velocity.as_dvec3(),
                    orientation: dr::euler_to_matrix(f64::from(o.psi), f64::from(o.theta), f64::from(o.phi)),
                };
                self.last[i] = Some((state, t));
                if let Ok(bytes) = codec::encode(&Pdu::EntityState(es)) {
                    out.push(bytes);
                }
            }
        }
        out
    }
}

/// A scene position in the exercise frame, for displays: (east, up, south) metres.
pub fn scene_position(e: &Exercise, location: DVec3) -> Vec3 {
    e.frame.to_scene(location).as_vec3()
}

/// Plays the exercise into a scene on a virtual clock where DIS time is scene time: every `dt` seconds from 0
/// to `until`, the PDUs due then go to the scene's inbox and `advance` moves the scene to that moment. For
/// stills, goldens and `x3d-view render --exercise`, which need the same picture on every run.
pub fn play(
    scene: &mut crate::Scene,
    sender: &mut Sender,
    until: f64,
    dt: f64,
    mut advance: impl FnMut(&mut crate::Scene, f64),
) {
    scene.dis_set_clock(0.0, 0.0);
    let dt = dt.max(1e-3);
    let steps = (until.max(0.0) / dt).ceil().min(1e6) as u64;
    for k in 0..=steps {
        let t = (k as f64 * dt).min(until.max(0.0));
        for bytes in sender.step(t) {
            scene.dis_receive(&bytes, None);
        }
        advance(scene, t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thirty_one_unique_tracks_over_all_nine_algorithms() {
        let e = Exercise::standard();
        assert_eq!(e.tracks.len(), 31);
        let mut ids: Vec<u16> = e.tracks.iter().map(|t| t.entity).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 31);
        assert!(!ids.contains(&9), "9 is kept for a writer in the scene");
        for a in 1..=9 {
            assert!(e.tracks.iter().any(|t| t.algorithm == a), "algorithm {a}");
        }
    }

    #[test]
    fn kite_flies_at_100_metres_a_second_nose_first() {
        let e = Exercise::standard();
        let t = e.truth(0, 3.0);
        assert!((t.velocity.length() - 100.0).abs() < 0.01, "{}", t.velocity.length());
        // On the first straight it flies north, level: body x along the velocity.
        let fwd = t.world_to_body * t.velocity.normalize();
        assert!((fwd - DVec3::X).length() < 1e-3, "{fwd}");
        let p = e.frame.to_scene(t.location);
        assert!((p.y - 600.0).abs() < 0.5 && (p.x - 600.0).abs() < 0.5, "{p}");
    }

    /// Lesson 6 of the live DIS demo: compare algorithms on the same flight. KITE 01's mean error one second
    /// after a PDU, reckoned by each algorithm, over a few laps of the racetrack.
    #[test]
    fn same_flight_error_by_algorithm() {
        let e = Exercise::standard();
        let mean = |a: u8| {
            let n = 200;
            (0..n)
                .map(|k| {
                    let t = f64::from(k) * 0.97;
                    let g = dr::extrapolate(&e.truth(0, t).state(a), 1.0);
                    g.location.distance(e.truth(0, t + 1.0).location)
                })
                .sum::<f64>()
                / f64::from(n)
        };
        let table: Vec<(u8, f64)> = (1..=9).map(|a| (a, mean(a))).collect();
        let err = |a: u8| table[usize::from(a - 1)].1;
        assert!(err(1) > 99.0, "static stays a second of flight behind: {table:?}");
        assert!(err(4) < err(2) / 2.0, "acceleration helps in the turns: {table:?}");
        assert!(err(6) < err(2) / 2.0, "so does turning the body velocity with the body rates: {table:?}");
        assert!(err(2) < 5.0, "{table:?}");
    }

    /// Thresholds bound what a receiver sees: never more than about the threshold off.
    #[test]
    fn thresholds_bound_the_receivers_error() {
        let mut s = Sender::new(Exercise::standard());
        let mut sent = 0;
        let mut worst: f64 = 0.0;
        for k in 0..600 {
            let t = 1000.0 + f64::from(k) / 10.0;
            sent += s.step(t).len();
            for (i, last) in s.last.iter().enumerate() {
                if let Some((st, at)) = last {
                    let g = dr::extrapolate(st, t - at);
                    worst = worst.max(g.location.distance(s.exercise.truth(i, t).location));
                }
            }
        }
        // 31 tracks for a minute at 10 Hz would be 18 600 PDUs.
        assert!(sent > 31 && sent < 6000, "{sent}");
        assert!(worst < 1.0, "{worst}");
    }
}
