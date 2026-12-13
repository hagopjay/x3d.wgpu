//! The DIS show without a network, for a browser page: the exercise and the raid make real PDU octets, the
//! scene reads them, and this reports what went over the "wire" and what every track is doing, as JSON.

use super::codec::{self, Pdu};
use super::exercise::{Exercise, Sender};
use super::raid::{self, Doctrine, Raid, ThingKind};
use crate::Scene;
use glam::{DVec3, Vec3};
use std::fmt::Write;

/// The traffic sources of one show. Time is the scene's own clock, in seconds.
#[derive(Debug, Clone)]
pub struct Show {
    sender: Sender,
    raid: Raid,
}

impl Default for Show {
    fn default() -> Self {
        let exercise = Exercise::standard();
        Self { sender: Sender::new(exercise.clone()), raid: Raid::new(exercise) }
    }
}

impl Show {
    pub fn set_doctrine(&mut self, d: Doctrine, t: f64) {
        self.raid.set_doctrine(d, t);
    }

    /// The datagrams due at `t`.
    pub fn step(&mut self, t: f64) -> Vec<Vec<u8>> {
        let mut out = self.sender.step(t);
        out.extend(self.raid.step(t));
        out
    }

    /// Every track the scene is showing and, for the exercise's, how far its dead reckoning is from the truth.
    pub fn board(&self, scene: &Scene, t: f64) -> String {
        let e = &self.sender.exercise;
        let (number, tau) = self.raid.clock(t);
        let doctrine = self.raid.doctrine();
        let flying = raid::alive(doctrine, number, tau);
        let mut rows = Vec::new();
        for (entity, shown, age) in scene.dis_shown() {
            let row = if let Some(i) = e.tracks.iter().position(|x| x.entity == entity) {
                let track = &e.tracks[i];
                let truth = e.truth(i, t);
                let at = e.frame.to_scene(truth.location);
                format!(
                    "\"name\":{:?},\"domain\":{},\"force\":{},\"alg\":{},\"speed\":{:.1},\"error\":{:.3}",
                    track.marking,
                    track.entity_type.domain,
                    track.force,
                    track.algorithm,
                    truth.velocity.length(),
                    at.distance(shown.as_dvec3()),
                )
            } else if let Some(x) = flying.iter().find(|x| x.entity == entity) {
                let (name, force) = match x.kind {
                    ThingKind::Raider => (format!("BANDIT {}", entity % 100 + 1), 2),
                    ThingKind::Interceptor => (format!("SHOT {}", entity % 100 - 29), 1),
                    ThingKind::Blast(_) => continue,
                };
                format!(
                    "\"name\":{name:?},\"domain\":2,\"force\":{force},\"alg\":2,\"speed\":{:.1}",
                    x.velocity.length()
                )
            } else {
                continue;
            };
            // Scene axes: x east, y up, z south.
            let p: Vec3 = shown;
            rows.push(format!(
                "{{\"id\":{entity},{row},\"x\":{:.1},\"y\":{:.1},\"z\":{:.1},\"age\":{:.2}}}",
                p.x, p.y, p.z, age
            ));
        }
        format!(
            "{{\"tracks\":[{}],\"raid\":{number},\"tau\":{tau:.2},\"cycle\":{},\"volley\":{},\"splashed\":{},\"leaked\":{}}}",
            rows.join(","),
            doctrine.cycle(),
            doctrine == Doctrine::Volley,
            self.raid.splashed,
            self.raid.leaked,
        )
    }
}

/// One datagram as JSON: its type, who it is about, the fields worth reading, and the octets in hex.
pub fn describe(bytes: &[u8]) -> Option<String> {
    let (kind, id, detail) = match codec::decode(bytes).ok()? {
        Pdu::EntityState(p) => {
            let t = p.entity_type;
            let at: DVec3 = p.location;
            (
                "ENTITY STATE",
                p.id.entity,
                format!(
                    "{} type {}.{}.{}.{} force {} DR{} |v| {:.1} m/s ECEF {:.0} {:.0} {:.0} psi {:.2}",
                    p.marking,
                    t.kind,
                    t.domain,
                    t.country,
                    t.category,
                    p.force,
                    p.dead_reckoning.algorithm,
                    p.linear_velocity.length(),
                    at.x,
                    at.y,
                    at.z,
                    p.orientation.psi,
                ),
            )
        }
        Pdu::Fire(p) => ("FIRE", p.munition_id.entity, format!("at {} range {:.0}", p.target.entity, p.range)),
        Pdu::Detonation(p) => {
            ("DETONATION", p.munition_id.entity, format!("on {} result {}", p.target.entity, p.result))
        }
        Pdu::RemoveEntity(p) => ("REMOVE ENTITY", p.receiving.entity, String::new()),
        _ => return None,
    };
    let mut hex = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(hex, "{b:02x}");
    }
    Some(format!("{{\"type\":{kind:?},\"id\":{id},\"len\":{},\"detail\":{detail:?},\"hex\":\"{hex}\"}}", bytes.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_board_reports_every_track_near_where_it_really_is() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes/27_dis_scope.x3d");
        let mut scene = crate::load(&path).unwrap();
        scene.dis_set_clock(0.0, 0.0);
        let mut show = Show::default();
        for k in 0..=600 {
            let t = f64::from(k) / 60.0;
            for bytes in show.step(t) {
                assert!(describe(&bytes).is_some_and(|d| d.contains("\"hex\":\"07")));
                scene.dis_receive(&bytes, None);
            }
            scene.advance(t);
        }
        let board = show.board(&scene, 10.0);
        // By 10 s the first two raiders are gone and the third is on its way in.
        assert!(board.contains("\"KITE 01\"") && board.contains("BANDIT 3"), "{board}");
        let field =
            |row: &str, key: &str| -> Option<f64> { row.split_once(key)?.1.split([',', '}']).next()?.parse().ok() };
        // Static (algorithm 1) tracks trail by design here: the receiver's 0.4 s blend restarts on every PDU.
        let errors: Vec<f64> = board
            .split("{\"id\":")
            .filter(|row| field(row, "\"alg\":").is_some_and(|a| a > 1.0))
            .filter_map(|row| field(row, "\"error\":"))
            .collect();
        assert!(errors.len() >= 26 && errors.iter().all(|e| *e < 5.0), "{errors:?}");
    }
}
