//! A raid on the scope's centre, played over real DIS on top of the exercise: hostiles fly in, interceptors
//! go out to meet them, and each hit (or leak) blooms. Everything is a pure function of time, like
//! [`super::exercise`], so it needs no network to test and a restarted sender rejoins the same raid.
//!
//! On the wire it is ordinary traffic: Entity State for raiders and interceptors, a Fire PDU at launch, a
//! Detonation PDU at the hit, and Remove Entity when something is gone. The explosion is a flipbook: one
//! short-lived entity per frame, each with its own entity type, so a DISEntityManager needs no new feature.

use super::codec::{self, EntityId, EntityState, EntityType, Euler, EventId, Pdu};
use super::dr::{self, drm};
use super::exercise::Exercise;
use glam::DVec3;
use std::collections::BTreeMap;

/// Seconds from one raid to the next.
pub const CYCLE: f64 = 28.0;
/// Raiders per raid.
pub const WAVE: usize = 7;
const SPAWN_RANGE: f64 = 2300.0;
const RAIDER_SPEED: f64 = 190.0;
const INTERCEPTOR_SPEED: f64 = 520.0;
/// Explosion frames, and how long each shows.
pub const BLAST_FRAMES: usize = 5;
const FRAME_SECONDS: f64 = 0.22;
/// Entity type category that marks a raider, so it gets its own glyph.
pub const RAIDER_CATEGORY: u8 = 99;
/// Entity type domain that marks an explosion frame (with `kind` 2; the category is the frame, from 1).
pub const BLAST_DOMAIN: u8 = 9;

/// How the defence answers one raider.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Engagement {
    /// Meet it this many metres from the centre.
    InterceptAt(f64),
    /// Nobody fires: it reaches the centre.
    Leak,
}

/// The defence's doctrine: what happens to raider `i` of raid number `raid`. Change this to change the show.
pub fn doctrine(raid: u64, i: usize) -> Engagement {
    // One raider slips through every third raid; the others are met in three shells.
    if raid % 3 == 2 && i == 4 {
        return Engagement::Leak;
    }
    Engagement::InterceptAt([1500.0, 1100.0, 700.0][i % 3])
}

/// One raider's times within a raid, in seconds from the raid's start.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Plan {
    spawn: f64,
    launch: Option<f64>,
    end: f64,
}

fn plan(raid: u64, i: usize) -> Plan {
    let spawn = 1.0 + i as f64 * 1.9;
    let reach = |range: f64| spawn + (SPAWN_RANGE - range) / RAIDER_SPEED;
    match doctrine(raid, i) {
        Engagement::Leak => Plan { spawn, launch: None, end: reach(0.0) },
        Engagement::InterceptAt(range) => {
            let range = range.clamp(0.0, SPAWN_RANGE);
            let end = reach(range);
            Plan { spawn, launch: Some((end - range / INTERCEPTOR_SPEED).max(0.0)), end }
        }
    }
}

/// Where raider `i` is (east, north, up) `tau` seconds into raid `raid`: straight in, weaving.
fn raider_at(raid: u64, i: usize, tau: f64) -> DVec3 {
    let p = plan(raid, i);
    let bearing = (raid as f64 * 1.3 + i as f64 * 2.399_963_229_728_653).rem_euclid(std::f64::consts::TAU);
    let range = (SPAWN_RANGE - RAIDER_SPEED * (tau - p.spawn)).max(0.0);
    let weave = 110.0 * (range / SPAWN_RANGE) * ((tau - p.spawn) * 1.7 + i as f64).sin();
    let (s, c) = bearing.sin_cos();
    DVec3::new(range * s + weave * c, range * c - weave * s, 300.0)
}

/// Something of the raid that exists at a moment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thing {
    pub entity: u16,
    pub kind: ThingKind,
    pub position: DVec3,
    pub velocity: DVec3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThingKind {
    Raider,
    Interceptor,
    /// Explosion frame, from 0.
    Blast(usize),
}

/// Entity numbers: the exercise ends at 32, so the raid starts well above it.
const RAIDER_ID: u16 = 100;
const INTERCEPTOR_ID: u16 = 130;
const BLAST_ID: u16 = 200;

/// Which raider an entity of the raid belongs to.
fn raider_of(entity: u16) -> usize {
    usize::from(match entity {
        BLAST_ID.. => (entity - BLAST_ID) / 10,
        INTERCEPTOR_ID.. => entity - INTERCEPTOR_ID,
        _ => entity - RAIDER_ID,
    })
}

/// Everything alive at `t` (seconds on the sender's clock).
pub fn alive(t: f64) -> Vec<Thing> {
    let raid = (t / CYCLE).floor().max(0.0) as u64;
    let tau = t.rem_euclid(CYCLE);
    let mut out = Vec::new();
    for i in 0..WAVE {
        let p = plan(raid, i);
        let n = i as u16;
        if tau >= p.spawn && tau < p.end {
            let h = 0.05;
            out.push(Thing {
                entity: RAIDER_ID + n,
                kind: ThingKind::Raider,
                position: raider_at(raid, i, tau),
                velocity: (raider_at(raid, i, tau + h) - raider_at(raid, i, tau - h)) / (2.0 * h),
            });
        }
        if let Some(launch) = p.launch {
            if tau >= launch && tau < p.end {
                let target = raider_at(raid, i, p.end);
                out.push(Thing {
                    entity: INTERCEPTOR_ID + n,
                    kind: ThingKind::Interceptor,
                    position: target * ((tau - launch) / (p.end - launch)),
                    velocity: target / (p.end - launch),
                });
            }
        }
        let since = tau - p.end;
        if since >= 0.0 && since < FRAME_SECONDS * BLAST_FRAMES as f64 {
            let frame = ((since / FRAME_SECONDS) as usize).min(BLAST_FRAMES - 1);
            out.push(Thing {
                entity: BLAST_ID + n * 10 + frame as u16,
                kind: ThingKind::Blast(frame),
                position: raider_at(raid, i, p.end),
                velocity: DVec3::ZERO,
            });
        }
    }
    out
}

fn entity_type(kind: ThingKind) -> EntityType {
    let (kind, domain, category) = match kind {
        ThingKind::Raider => (1, 2, RAIDER_CATEGORY),
        ThingKind::Interceptor => (2, 2, 1),
        ThingKind::Blast(frame) => (2, BLAST_DOMAIN, frame as u8 + 1),
    };
    EntityType { kind, domain, category, ..Default::default() }
}

/// Turns [`alive`] into PDUs, remembering only what a receiver has been told exists.
#[derive(Debug, Clone)]
pub struct Raid {
    exercise: Exercise,
    /// Seconds between Entity State PDUs of one mover.
    interval: f64,
    /// Entity number → when it last spoke.
    told: BTreeMap<u16, f64>,
    events: u16,
    pub splashed: u32,
    pub leaked: u32,
}

impl Raid {
    pub fn new(exercise: Exercise) -> Self {
        Self { exercise, interval: 0.05, told: BTreeMap::new(), events: 0, splashed: 0, leaked: 0 }
    }

    fn id(&self, entity: u16) -> EntityId {
        EntityId { site: self.exercise.site, application: self.exercise.application, entity }
    }

    fn header(&self, pdu_type: u8, t: f64) -> codec::Header {
        let stamp = codec::seconds_to_timestamp(t.rem_euclid(3600.0), true);
        codec::Header::new(pdu_type, self.exercise.exercise, stamp)
    }

    fn entity_state(&self, thing: &Thing, t: f64) -> EntityState {
        let frame = &self.exercise.frame;
        // East, north, up → scene (x east, y up, z south) → geocentric.
        let scene = |p: DVec3| DVec3::new(p.x, p.z, -p.y);
        let location = frame.to_world(scene(thing.position));
        let velocity = frame.vector_to_world(scene(thing.velocity));
        let heading = thing.velocity.x.atan2(thing.velocity.y);
        let attitude = dr::euler_to_matrix(heading, 0.0, 0.0) * self.exercise.world_to_ned();
        let (psi, theta, phi) = dr::matrix_to_euler(attitude);
        let ty = entity_type(thing.kind);
        let mut es = EntityState {
            header: self.header(codec::pdu_type::ENTITY_STATE, t),
            id: self.id(thing.entity),
            force: if thing.kind == ThingKind::Raider { 2 } else { 1 },
            entity_type: ty,
            alternative_type: ty,
            linear_velocity: velocity.as_vec3(),
            location,
            orientation: Euler { psi: psi as f32, theta: theta as f32, phi: phi as f32 },
            marking_charset: 1,
            ..Default::default()
        };
        es.dead_reckoning.algorithm = if thing.velocity == DVec3::ZERO { drm::STATIC } else { drm::FPW };
        es
    }

    /// The PDUs due at `t`.
    pub fn step(&mut self, t: f64) -> Vec<Vec<u8>> {
        let things = alive(t);
        let mut pdus = Vec::new();
        let gone: Vec<u16> = self.told.keys().copied().filter(|id| !things.iter().any(|x| x.entity == *id)).collect();
        for entity in gone {
            self.told.remove(&entity);
            pdus.push(Pdu::RemoveEntity(codec::RemoveEntity {
                header: self.header(codec::pdu_type::REMOVE_ENTITY, t),
                originating: self.id(0),
                receiving: self.id(entity),
                ..Default::default()
            }));
        }
        for thing in &things {
            let last = self.told.get(&thing.entity).copied();
            // A blast frame never moves: once is enough.
            let still = matches!(thing.kind, ThingKind::Blast(_));
            if last.is_some_and(|at| still || t - at < self.interval) {
                continue;
            }
            pdus.push(Pdu::EntityState(self.entity_state(thing, t)));
            self.told.insert(thing.entity, t);
            if last.is_some() {
                continue;
            }
            let i = raider_of(thing.entity) as u16;
            let state = self.entity_state(thing, t);
            match thing.kind {
                ThingKind::Interceptor => {
                    self.events = self.events.wrapping_add(1);
                    pdus.push(Pdu::Fire(codec::Fire {
                        header: self.header(codec::pdu_type::FIRE, t),
                        firing: self.id(3),
                        target: self.id(RAIDER_ID + i),
                        munition_id: self.id(thing.entity),
                        event: EventId { site: 1, application: 1, event: self.events },
                        location: state.location,
                        velocity: state.linear_velocity,
                        range: thing.velocity.length() as f32,
                        ..Default::default()
                    }));
                }
                ThingKind::Blast(0) => {
                    let raid = (t / CYCLE).floor().max(0.0) as u64;
                    let leak = doctrine(raid, usize::from(i)) == Engagement::Leak;
                    *(if leak { &mut self.leaked } else { &mut self.splashed }) += 1;
                    pdus.push(Pdu::Detonation(codec::Detonation {
                        header: self.header(codec::pdu_type::DETONATION, t),
                        firing: self.id(3),
                        target: self.id(RAIDER_ID + i),
                        munition_id: self.id(INTERCEPTOR_ID + i),
                        event: EventId { site: 1, application: 1, event: self.events },
                        location: state.location,
                        result: 1,
                        ..Default::default()
                    }));
                }
                _ => {}
            }
        }
        pdus.iter().filter_map(|p| codec::encode(p).ok()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interceptors_arrive_where_their_raider_is() {
        for raid in 0..6 {
            for i in 0..WAVE {
                let p = plan(raid, i);
                let Some(launch) = p.launch else { continue };
                assert!(launch < p.end && p.end + FRAME_SECONDS * BLAST_FRAMES as f64 <= CYCLE, "{p:?}");
                let t = raid as f64 * CYCLE + p.end - 1e-6;
                let at = |id: u16| alive(t).into_iter().find(|x| x.entity == id).map(|x| x.position);
                let (a, b) = (at(RAIDER_ID + i as u16).unwrap(), at(INTERCEPTOR_ID + i as u16).unwrap());
                assert!(a.distance(b) < 1.0, "raid {raid} raider {i}: {a} {b}");
            }
        }
    }

    #[test]
    fn one_leaks_every_third_raid_and_the_wire_cleans_up_after_itself() {
        let mut raid = Raid::new(Exercise::standard());
        let mut told = std::collections::BTreeSet::new();
        for k in 0..(3.0 * CYCLE * 100.0) as u32 {
            for bytes in raid.step(f64::from(k) / 100.0) {
                match codec::decode(&bytes).unwrap() {
                    Pdu::EntityState(es) => _ = told.insert(es.id.entity),
                    Pdu::RemoveEntity(r) => assert!(told.remove(&r.receiving.entity)),
                    _ => {}
                }
            }
        }
        assert_eq!((raid.splashed, raid.leaked), (3 * WAVE as u32 - 1, 1));
        assert!(told.is_empty(), "left on the receiver's scope: {told:?}");
    }

    /// The scope maps every raid entity type to its own model, and retires each one when told.
    #[test]
    fn the_scope_draws_a_raid_and_clears_it() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes/27_dis_scope.x3d");
        let mut scene = crate::load(&path).unwrap();
        let before = scene.draws.len();
        let mut raid = Raid::new(Exercise::standard());
        scene.dis_set_clock(0.0, 0.0);
        let mut most = 0;
        for k in 0..(CYCLE * 50.0) as u32 {
            let t = f64::from(k) / 50.0;
            for bytes in raid.step(t) {
                scene.dis_receive(&bytes, None);
            }
            scene.advance(t);
            most = most.max(scene.dis.managers[0].entities.len());
        }
        let manager = &scene.dis.managers[0];
        assert!(most >= 4, "{most}");
        assert!(manager.entities.is_empty(), "{:?}", manager.entities.keys());
        assert!(scene.draws.len() > before);
        for ty in [ThingKind::Raider, ThingKind::Interceptor, ThingKind::Blast(4)] {
            let key = entity_type(ty);
            let won = manager.pick(&key).unwrap();
            let own = [u16::from(key.kind), u16::from(key.domain), 0, u16::from(key.category)];
            // The interceptor's mapping leaves the category open; the others name it.
            let own = if ty == ThingKind::Interceptor { [own[0], own[1], 0, 0] } else { own };
            assert_eq!(won.key[..4], own, "{ty:?}");
            assert!(won.model.is_some(), "{ty:?}: model not loaded");
        }
    }
}
