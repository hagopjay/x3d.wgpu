//! The DIS nodes at run time: EspduTransform, the three radio PDU nodes and DISEntityManager.
//!
//! 🎨 The host hands datagrams in ([`crate::Scene::dis_receive`]) and takes datagrams out
//! ([`crate::Scene::dis_take_outgoing`]); every frame [`crate::Scene::advance`] decodes what came in, moves
//! readers by dead reckoning, spawns and retires a DISEntityManager's entities, and lets writers speak. The
//! scene never opens a socket itself, so the same runtime serves the desktop viewer (UDP), a web page (a
//! WebSocket gateway) and tests (bytes in a `Vec`).
//!
//! Improvements over the live DIS demo it was ported from:
//! - readers **converge** on a new PDU over [`Dis::smoothing`] seconds instead of jumping to it;
//! - writers send when their own dead reckoning drifts more than [`Dis::threshold_metres`] or
//!   [`Dis::threshold_radians`] from the truth (IEEE 1278.1's thresholds), and at `writeInterval` as a heartbeat;
//! - Fire, Detonation, Collision and Remove Entity PDUs drive `firedTime`, `detonateTime`, `collideTime` and the
//!   removal of a manager's entities;
//! - radio frequencies keep all 64 bits inside (X3D's field is SFInt32 and gets the clamped value);
//! - entities are placed in the scene's GeoOrigin frame when it has one.
//!
//! Axes: DIS world coordinates are geocentric; body axes are x forward, y right, z down. A model is drawn
//! nose along +x, top along +y, right side along +z, so model (x, y, z) = body (x, −z, y).

use super::codec::{self, EntityId, EntityState, EntityType, EventId, Pdu};
use super::dr::{self, drm};
use crate::geo::{Ellipsoid, GeoFrame};
use crate::runtime::{List, Value};
use glam::{DMat3, DQuat, DVec3, Quat, Vec3};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Datagrams kept between frames in each direction; older ones are dropped (and counted).
pub const MAX_QUEUE: usize = 4096;
/// Entities one DISEntityManager will create.
pub const MAX_ENTITIES: usize = 1024;
/// The DIS port when a node names port 0.
pub const DEFAULT_PORT: u16 = 3000;

/// Model axes → body axes.
pub fn model_to_body() -> DMat3 {
    dr::rows([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0])
}

/// Where the DIS world sits in the scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame(pub GeoFrame);

impl Default for Frame {
    /// No GeoOrigin: scene coordinates are geocentric metres (X3D 28.2.1).
    fn default() -> Self {
        Frame(GeoFrame { origin: DVec3::ZERO, rotate: DMat3::IDENTITY })
    }
}

impl Frame {
    /// A local frame at latitude and longitude (degrees) and height: x east, y up, z south.
    pub fn local(lat: f64, lon: f64, h: f64) -> Self {
        Frame(GeoFrame::new(Ellipsoid::WGS84.to_geocentric(lat.to_radians(), lon.to_radians(), h), true))
    }
    pub fn to_scene(&self, gc: DVec3) -> DVec3 {
        self.0.to_scene_f64(gc)
    }
    pub fn to_world(&self, p: DVec3) -> DVec3 {
        self.0.to_geocentric(p)
    }
    pub fn vector_to_scene(&self, v: DVec3) -> DVec3 {
        self.0.rotate * v
    }
    pub fn vector_to_world(&self, v: DVec3) -> DVec3 {
        self.0.rotate.transpose() * v
    }
    /// The model → scene rotation for a DIS world → body matrix.
    pub fn model_rotation(&self, world_to_body: DMat3) -> DMat3 {
        self.0.rotate * world_to_body.transpose() * model_to_body()
    }
    /// And back: the world → body matrix for a model → scene rotation.
    pub fn world_to_body(&self, model_rotation: DMat3) -> DMat3 {
        (self.0.rotate.transpose() * model_rotation * model_to_body().transpose()).transpose()
    }
}

/// `networkMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    #[default]
    StandAlone,
    Reader,
    Writer,
}

impl Mode {
    pub fn parse(s: &str) -> Self {
        match s {
            "networkReader" => Mode::Reader,
            "networkWriter" => Mode::Writer,
            _ => Mode::StandAlone,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Mode::StandAlone => "standAlone",
            Mode::Reader => "networkReader",
            Mode::Writer => "networkWriter",
        }
    }
}

/// An event value that owns its data until it is handed to the event graph's pool.
#[derive(Debug, Clone, PartialEq)]
pub enum Out {
    V(Value),
    S(String),
    L(List),
}

impl Out {
    fn i(x: impl Into<i64>) -> Self {
        Out::V(Value::Int(x.into().clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32))
    }
}

/// One datagram.
#[derive(Debug, Clone, PartialEq)]
pub struct Packet {
    pub bytes: Vec<u8>,
    pub address: String,
    pub port: u16,
}

/// The fields every DIS node shares.
#[derive(Debug, Clone, PartialEq)]
pub struct Net {
    pub mode: Mode,
    pub enabled: bool,
    pub address: String,
    /// 0: any port when reading, [`DEFAULT_PORT`] when writing.
    pub port: u16,
    pub read_interval: f64,
    pub write_interval: f64,
    /// `isActive` as last sent.
    pub active: bool,
    pub last_heard: f64,
    pub last_applied: f64,
    pub last_write: f64,
    /// Modes not yet announced (`isNetworkReader`, …).
    pub announce: bool,
    pub received: u64,
    pub written: u64,
}

impl Default for Net {
    fn default() -> Self {
        Self {
            mode: Mode::StandAlone,
            enabled: true,
            address: "localhost".into(),
            port: 0,
            read_interval: 0.1,
            write_interval: 1.0,
            active: false,
            last_heard: f64::NEG_INFINITY,
            last_applied: f64::NEG_INFINITY,
            last_write: f64::NEG_INFINITY,
            announce: true,
            received: 0,
            written: 0,
        }
    }
}

impl Net {
    /// Whether a datagram from `channel` is for this node: port 0 and address `localhost` (or empty) take any.
    pub fn hears(&self, channel: Option<(&str, u16)>) -> bool {
        let Some((address, port)) = channel else { return true };
        (self.port == 0 || self.port == port)
            && (self.address.is_empty()
                || self.address.eq_ignore_ascii_case("localhost")
                || self.address.eq_ignore_ascii_case(address))
    }

    fn destination(&self) -> (String, u16) {
        let a = if self.address.is_empty() { "localhost".to_owned() } else { self.address.clone() };
        (a, if self.port == 0 { DEFAULT_PORT } else { self.port })
    }

    /// A mode change (28.2.3) sends each of `isStandAlone`, `isNetworkReader`, `isNetworkWriter` that
    /// changes, into `out`, in the timestamp of the change. It also counts as the announcement at load.
    fn set(&mut self, field: &str, v: Value, text: Option<&str>, out: &mut Vec<(&'static str, Out)>) -> bool {
        match field {
            "networkMode" => text.map(|t| {
                let (was, m) = (self.mode, Mode::parse(t));
                self.mode = m;
                if m != was {
                    self.announce = false;
                    for (name, mode) in [
                        ("isStandAlone", Mode::StandAlone),
                        ("isNetworkReader", Mode::Reader),
                        ("isNetworkWriter", Mode::Writer),
                    ] {
                        if (was == mode) != (m == mode) {
                            out.push((name, Out::V(Value::Bool(m == mode))));
                        }
                    }
                }
            }),
            "enabled" => v.boolean().map(|b| self.enabled = b),
            "address" => text.map(|t| self.address = t.to_owned()),
            "port" => v.int().map(|p| self.port = p.clamp(0, 65535) as u16),
            "readInterval" => v.time().map(|t| self.read_interval = t.max(0.0)),
            "writeInterval" => v.time().map(|t| self.write_interval = t.max(0.0)),
            _ => None,
        }
        .is_some()
    }

    fn get(&self, field: &str) -> Option<Out> {
        Some(match field {
            "networkMode" => Out::S(self.mode.name().into()),
            "enabled" => Out::V(Value::Bool(self.enabled)),
            "address" => Out::S(self.address.clone()),
            "port" => Out::i(self.port),
            "readInterval" => Out::V(Value::Time(self.read_interval)),
            "writeInterval" => Out::V(Value::Time(self.write_interval)),
            "isActive" => Out::V(Value::Bool(self.active)),
            "isNetworkReader" => Out::V(Value::Bool(self.mode == Mode::Reader)),
            "isNetworkWriter" => Out::V(Value::Bool(self.mode == Mode::Writer)),
            "isStandAlone" => Out::V(Value::Bool(self.mode == Mode::StandAlone)),
            _ => return None,
        })
    }

    fn announce(&mut self, out: &mut Vec<(&'static str, Out)>) {
        if std::mem::take(&mut self.announce) {
            out.push(("isNetworkReader", Out::V(Value::Bool(self.mode == Mode::Reader))));
            out.push(("isNetworkWriter", Out::V(Value::Bool(self.mode == Mode::Writer))));
            out.push(("isStandAlone", Out::V(Value::Bool(self.mode == Mode::StandAlone))));
        }
    }

    fn activate(&mut self, on: bool, out: &mut Vec<(&'static str, Out)>) {
        if self.active != on {
            self.active = on;
            out.push(("isActive", Out::V(Value::Bool(on))));
        }
    }
}

const ARTICULATION_OUT: [&str; 8] = [
    "articulationParameterValue0",
    "articulationParameterValue1",
    "articulationParameterValue2",
    "articulationParameterValue3",
    "articulationParameterValue4",
    "articulationParameterValue5",
    "articulationParameterValue6",
    "articulationParameterValue7",
];

/// Fields a reader may change when a PDU is applied: compared before and after, and sent when they differ.
const ESPDU_READ_FIELDS: &[&str] = &[
    "forceID",
    "entityKind",
    "entityDomain",
    "entityCountry",
    "entityCategory",
    "entitySubcategory",
    "entitySpecific",
    "entityExtra",
    "marking",
    "deadReckoning",
    "linearVelocity",
    "linearAcceleration",
    "geoCoords",
    "articulationParameterCount",
    "articulationParameterArray",
    "articulationParameterDesignatorArray",
    "articulationParameterChangeIndicatorArray",
    "articulationParameterIdPartAttachedToArray",
    "articulationParameterTypeArray",
];

/// Fire and detonation fields of an EspduTransform.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Munition {
    pub munition: EntityId,
    pub start: Vec3,
    pub end: Vec3,
    pub quantity: i32,
    pub rate: i32,
    pub warhead: i32,
    pub fuse: i32,
    pub range: f32,
    pub fire_mission_index: i32,
    pub event: EventId,
    pub detonation_location: Vec3,
    pub detonation_relative_location: Vec3,
    pub detonation_result: i32,
    pub collision_type: i32,
}

/// A reader blending from where it was shown to where a new PDU puts it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Blend {
    since: f64,
    offset: DVec3,
    turn: DQuat,
}

/// An EspduTransform.
#[derive(Debug, Clone, PartialEq)]
pub struct Espdu {
    /// Its transform nodes (one per instance).
    pub nodes: Vec<u32>,
    /// Its node in the event graph, when ROUTEs or SAI reach it.
    pub anim: Option<u32>,
    /// The DISEntityManager that made it, and its switch there.
    pub spawned: Option<(u32, u32)>,
    /// A manager's entity that went away (hidden; its node and model wait in case it comes back).
    pub retired: bool,
    pub net: Net,
    /// Identity, type, marking, algorithm and articulation parameters, as they go out (writer) or came in (reader).
    pub pdu: EntityState,
    /// Scene space.
    pub translation: Vec3,
    pub rotation: Quat,
    /// Scene axes for algorithms 1–5, model axes for 6–9.
    pub linear_velocity: Vec3,
    pub linear_acceleration: Vec3,
    pub geo_coords: DVec3,
    pub munition: Munition,
    pending: Option<(EntityState, f64)>,
    state: Option<(dr::State, f64)>,
    blend: Option<Blend>,
    shown: Option<(DVec3, DQuat)>,
    samples: Vec<(f64, Vec3)>,
    estimated_velocity: Vec3,
    /// What the last PDU written said, and when: the writer's own dead reckoning.
    sent: Option<(dr::State, f64)>,
    fire: bool,
    /// Events waiting for the cascade.
    pub out: Vec<(&'static str, Out)>,
}

impl Default for Espdu {
    fn default() -> Self {
        let mut pdu = EntityState { marking_charset: 1, ..Default::default() };
        pdu.dead_reckoning.algorithm = drm::FPW;
        Self {
            nodes: Vec::new(),
            anim: None,
            spawned: None,
            retired: false,
            net: Net::default(),
            pdu,
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            linear_acceleration: Vec3::ZERO,
            geo_coords: DVec3::ZERO,
            munition: Munition::default(),
            pending: None,
            state: None,
            blend: None,
            shown: None,
            samples: Vec::new(),
            estimated_velocity: Vec3::ZERO,
            sent: None,
            fire: false,
            out: Vec::new(),
        }
    }
}

fn ints<T: Copy>(v: &[codec::VariableParameter], f: impl Fn(&codec::VariableParameter) -> T) -> Vec<T> {
    v.iter().map(f).collect()
}

impl Espdu {
    pub fn id(&self) -> EntityId {
        self.pdu.id
    }

    /// The value of a field, by its normal-form name.
    pub fn get(&self, field: &str) -> Option<Out> {
        if let Some(v) = self.net.get(field) {
            return Some(v);
        }
        let p = &self.pdu;
        let t = &p.entity_type;
        let m = &self.munition;
        let vp = &p.parameters;
        Some(match field {
            "siteID" => Out::i(p.id.site),
            "applicationID" => Out::i(p.id.application),
            "entityID" => Out::i(p.id.entity),
            "forceID" => Out::i(p.force),
            "entityKind" => Out::i(t.kind),
            "entityDomain" => Out::i(t.domain),
            "entityCountry" => Out::i(t.country),
            "entityCategory" => Out::i(t.category),
            "entitySubcategory" => Out::i(t.subcategory),
            "entitySpecific" => Out::i(t.specific),
            "entityExtra" => Out::i(t.extra),
            "marking" => Out::S(p.marking.clone()),
            "deadReckoning" => Out::i(p.dead_reckoning.algorithm),
            "translation" => Out::V(Value::Vec3(self.translation)),
            "rotation" => Out::V(Value::Rotation(self.rotation)),
            "linearVelocity" => Out::V(Value::Vec3(self.linear_velocity)),
            "linearAcceleration" => Out::V(Value::Vec3(self.linear_acceleration)),
            "geoCoords" => Out::V(Value::Vec3d(self.geo_coords)),
            "articulationParameterCount" => Out::i(vp.len() as i32),
            "articulationParameterArray" => Out::L(List::Float(ints(vp, |p| p.value))),
            "articulationParameterDesignatorArray" => Out::L(List::Int(ints(vp, |p| i32::from(p.record_type)))),
            "articulationParameterChangeIndicatorArray" => {
                Out::L(List::Int(ints(vp, |p| i32::from(p.change_indicator))))
            }
            "articulationParameterIdPartAttachedToArray" => {
                Out::L(List::Int(ints(vp, |p| i32::from(p.part_attached_to))))
            }
            "articulationParameterTypeArray" => Out::L(List::Int(ints(vp, |p| p.parameter_type as i32))),
            "munitionSiteID" => Out::i(m.munition.site),
            "munitionApplicationID" => Out::i(m.munition.application),
            "munitionEntityID" => Out::i(m.munition.entity),
            "munitionStartPoint" => Out::V(Value::Vec3(m.start)),
            "munitionEndPoint" => Out::V(Value::Vec3(m.end)),
            "munitionQuantity" => Out::i(m.quantity),
            "firingRate" => Out::i(m.rate),
            "firingRange" => Out::V(Value::Float(m.range)),
            "fireMissionIndex" => Out::i(m.fire_mission_index),
            "warhead" => Out::i(m.warhead),
            "fuse" => Out::i(m.fuse),
            "eventSiteID" => Out::i(m.event.site),
            "eventApplicationID" => Out::i(m.event.application),
            "eventNumber" => Out::i(m.event.event),
            "detonationLocation" => Out::V(Value::Vec3(m.detonation_location)),
            "detonationRelativeLocation" => Out::V(Value::Vec3(m.detonation_relative_location)),
            "detonationResult" => Out::i(m.detonation_result),
            "collisionType" => Out::i(m.collision_type),
            _ => {
                let i = ARTICULATION_OUT.iter().position(|n| *n == field)?;
                Out::V(Value::Float(vp.get(i).map_or(0.0, |p| p.value)))
            }
        })
    }

    /// Take an event (ROUTE or SAI). `text` is the string of an SFString value, `list` an MF value. True if
    /// the transform moved.
    pub fn set(&mut self, field: &str, v: Value, text: Option<&str>, list: Option<&List>) -> bool {
        if self.net.set(field, v, text, &mut self.out) {
            return false;
        }
        let u16_of = |v: Value| v.int().map(|i| i.clamp(0, 65535) as u16);
        let u8_of = |v: Value| v.int().map(|i| i.clamp(0, 255) as u8);
        let p = &mut self.pdu;
        let m = &mut self.munition;
        let mut moved = false;
        match field {
            "translation" => {
                if let Some(x) = v.vec3() {
                    self.translation = x;
                    moved = true;
                }
            }
            "rotation" => {
                if let Some(x) = v.rotation() {
                    self.rotation = x;
                    moved = true;
                }
            }
            "siteID" => _ = u16_of(v).map(|x| p.id.site = x),
            "applicationID" => _ = u16_of(v).map(|x| p.id.application = x),
            "entityID" => _ = u16_of(v).map(|x| p.id.entity = x),
            "forceID" => _ = u8_of(v).map(|x| p.force = x),
            "entityKind" => _ = u8_of(v).map(|x| p.entity_type.kind = x),
            "entityDomain" => _ = u8_of(v).map(|x| p.entity_type.domain = x),
            "entityCountry" => _ = u16_of(v).map(|x| p.entity_type.country = x),
            "entityCategory" => _ = u8_of(v).map(|x| p.entity_type.category = x),
            "entitySubcategory" => _ = u8_of(v).map(|x| p.entity_type.subcategory = x),
            "entitySpecific" => _ = u8_of(v).map(|x| p.entity_type.specific = x),
            "entityExtra" => _ = u8_of(v).map(|x| p.entity_type.extra = x),
            "marking" => _ = text.map(|t| p.marking = t.chars().filter(char::is_ascii).take(11).collect()),
            "deadReckoning" => _ = u8_of(v).map(|x| p.dead_reckoning.algorithm = x),
            "linearVelocity" => _ = v.vec3().map(|x| self.linear_velocity = x),
            "linearAcceleration" => _ = v.vec3().map(|x| self.linear_acceleration = x),
            "geoCoords" => _ = v.vec3d().map(|x| self.geo_coords = x),
            "articulationParameterCount" => {
                if let Some(n) = v.int() {
                    p.parameters.resize(n.clamp(0, 255) as usize, Default::default());
                }
            }
            "articulationParameterArray"
            | "articulationParameterDesignatorArray"
            | "articulationParameterChangeIndicatorArray"
            | "articulationParameterIdPartAttachedToArray"
            | "articulationParameterTypeArray" => {
                let values: Vec<f64> = match list {
                    Some(List::Float(x)) => x.iter().map(|&f| f64::from(f)).collect(),
                    Some(List::Int(x)) => x.iter().map(|&i| f64::from(i)).collect(),
                    _ => Vec::new(),
                };
                let n = values.len().min(255);
                if p.parameters.len() < n {
                    p.parameters.resize(n, Default::default());
                }
                for (q, &x) in p.parameters.iter_mut().zip(&values) {
                    match field {
                        "articulationParameterArray" => q.value = x as f32,
                        "articulationParameterDesignatorArray" => q.record_type = x.clamp(0.0, 255.0) as u8,
                        "articulationParameterChangeIndicatorArray" => q.change_indicator = x.clamp(0.0, 255.0) as u8,
                        "articulationParameterIdPartAttachedToArray" => {
                            q.part_attached_to = x.clamp(0.0, 65535.0) as u16;
                        }
                        _ => q.parameter_type = x.clamp(0.0, f64::from(u32::MAX)) as u32,
                    }
                }
            }
            "munitionSiteID" => _ = u16_of(v).map(|x| m.munition.site = x),
            "munitionApplicationID" => _ = u16_of(v).map(|x| m.munition.application = x),
            "munitionEntityID" => _ = u16_of(v).map(|x| m.munition.entity = x),
            "munitionStartPoint" => _ = v.vec3().map(|x| m.start = x),
            "munitionEndPoint" => _ = v.vec3().map(|x| m.end = x),
            "munitionQuantity" => _ = v.int().map(|x| m.quantity = x),
            "firingRate" => _ = v.int().map(|x| m.rate = x),
            "firingRange" => _ = v.float().map(|x| m.range = x),
            "fireMissionIndex" => _ = v.int().map(|x| m.fire_mission_index = x),
            "warhead" => _ = v.int().map(|x| m.warhead = x),
            "fuse" => _ = v.int().map(|x| m.fuse = x),
            "eventSiteID" => _ = u16_of(v).map(|x| m.event.site = x),
            "eventApplicationID" => _ = u16_of(v).map(|x| m.event.application = x),
            "eventNumber" => _ = u16_of(v).map(|x| m.event.event = x),
            "detonationLocation" => _ = v.vec3().map(|x| m.detonation_location = x),
            "detonationRelativeLocation" => _ = v.vec3().map(|x| m.detonation_relative_location = x),
            "detonationResult" => _ = v.int().map(|x| m.detonation_result = x),
            "collisionType" => _ = v.int().map(|x| m.collision_type = x),
            "fired1" | "fired2" => self.fire |= v.boolean() == Some(true),
            _ => {
                if let (Some(i), Some(x)) = (ARTICULATION_OUT.iter().position(|n| *n == field), v.float()) {
                    if p.parameters.len() <= i {
                        p.parameters.resize(i + 1, Default::default());
                    }
                    p.parameters[i].value = x;
                }
            }
        }
        moved
    }

    /// A PDU for a reader, applied when its readInterval allows.
    pub fn set_pending(&mut self, pdu: EntityState, arrival: f64) {
        self.pending = Some((pdu, arrival));
    }

    fn snapshot(&self) -> Vec<Option<Out>> {
        ESPDU_READ_FIELDS.iter().map(|f| self.get(f)).collect()
    }

    fn changed_since(&mut self, before: Vec<Option<Out>>) {
        for (f, b) in ESPDU_READ_FIELDS.iter().zip(before) {
            let now = self.get(f);
            if now != b {
                if let Some(v) = now {
                    self.out.push((f, v));
                }
            }
        }
    }

    /// Apply a reader's waiting PDU at `now`.
    fn apply(&mut self, frame: &Frame, now: f64, smoothing: f64, use_timestamps: bool) {
        let Some((pdu, arrival)) = self.pending.take() else { return };
        self.net.last_applied = now;
        let before = self.snapshot();
        let dr = &pdu.dead_reckoning;
        let o = pdu.orientation;
        let state = dr::State {
            algorithm: dr.algorithm,
            location: pdu.location,
            velocity: pdu.linear_velocity.as_dvec3(),
            acceleration: dr.linear_acceleration.as_dvec3(),
            angular_velocity: dr.angular_velocity.as_dvec3(),
            orientation: dr::euler_to_matrix(f64::from(o.psi), f64::from(o.theta), f64::from(o.phi)),
        };
        let t_ref = pdu_time(pdu.header.timestamp, arrival, use_timestamps);
        // Shown so far, and where the new state puts it now: blend from one to the other.
        if let Some((pos, rot)) = self.shown {
            let (p2, r2) = pose(frame, &state, now - t_ref);
            let offset = pos - p2;
            self.blend = (smoothing > 0.0 && offset.length() < 100.0).then(|| Blend {
                since: now,
                offset,
                turn: (rot * r2.inverse()).normalize(),
            });
        }
        self.state = Some((state, t_ref));
        let to_model = |v: Vec3| -> Vec3 {
            if dr::uses_body(dr.algorithm) {
                (model_to_body().transpose() * v.as_dvec3()).as_vec3()
            } else {
                frame.vector_to_scene(v.as_dvec3()).as_vec3()
            }
        };
        self.linear_velocity = to_model(pdu.linear_velocity);
        self.linear_acceleration = to_model(dr.linear_acceleration);
        let (lat, lon, h) = Ellipsoid::WGS84.to_geodetic(pdu.location);
        self.geo_coords = DVec3::new(lat.to_degrees(), lon.to_degrees(), h);
        let old: Vec<f32> = self.pdu.parameters.iter().map(|p| p.value).collect();
        self.pdu = pdu;
        self.changed_since(before);
        for (i, p) in self.pdu.parameters.iter().take(8).enumerate() {
            if old.get(i) != Some(&p.value) {
                self.out.push((ARTICULATION_OUT[i], Out::V(Value::Float(p.value))));
            }
        }
        self.out.push(("timestamp", Out::V(Value::Time(t_ref))));
        self.net.activate(true, &mut self.out);
    }

    /// Where a reader is shown at `now`, blending included.
    fn reckon(&mut self, frame: &Frame, now: f64, smoothing: f64) -> Option<(DVec3, DQuat)> {
        let (state, t_ref) = self.state.as_ref()?;
        let (mut p, mut r) = pose(frame, state, (now - t_ref).max(0.0));
        if let Some(b) = self.blend {
            let s = ((now - b.since) / smoothing).clamp(0.0, 1.0);
            let w = 1.0 - s * s * (3.0 - 2.0 * s);
            if w <= 0.0 {
                self.blend = None;
            } else {
                p += b.offset * w;
                r = (DQuat::IDENTITY.slerp(b.turn, w) * r).normalize();
            }
        }
        self.shown = Some((p, r));
        Some((p, r))
    }

    /// The writer's state now, in DIS terms.
    fn truth(&self, frame: &Frame) -> dr::State {
        let alg = self.pdu.dead_reckoning.algorithm;
        let model = DMat3::from_quat(self.rotation.as_dquat());
        let world_to_body = frame.world_to_body(model);
        let given = self.linear_velocity.length_squared() > 0.0;
        let v_scene = if given { self.linear_velocity } else { self.estimated_velocity }.as_dvec3();
        let a_scene = self.linear_acceleration.as_dvec3();
        let (velocity, acceleration) = if dr::uses_body(alg) {
            // linearVelocity is in model axes for the body algorithms; an estimate is in scene axes.
            let v = if given { model_to_body() * v_scene } else { world_to_body * frame.vector_to_world(v_scene) };
            (v, model_to_body() * a_scene)
        } else {
            (frame.vector_to_world(v_scene), frame.vector_to_world(a_scene))
        };
        dr::State {
            algorithm: alg,
            location: frame.to_world(self.translation.as_dvec3()),
            velocity: if alg == drm::STATIC { DVec3::ZERO } else { velocity },
            acceleration,
            angular_velocity: DVec3::ZERO,
            orientation: world_to_body,
        }
    }

    /// A writer measures its own velocity from the motion of `translation` (least squares over half a second),
    /// for authors who move it by ROUTE and leave `linearVelocity` at zero.
    fn sample(&mut self, now: f64) {
        self.samples.push((now, self.translation));
        let keep = self
            .samples
            .iter()
            .position(|(t, _)| now - t <= 0.5)
            .unwrap_or(0)
            .min(self.samples.len().saturating_sub(2));
        self.samples.drain(..keep);
        let s = &self.samples;
        if s.len() < 3 {
            return;
        }
        let n = s.len() as f64;
        let mt = s.iter().map(|x| x.0).sum::<f64>() / n;
        let mp = s.iter().map(|x| x.1.as_dvec3()).sum::<DVec3>() / n;
        let (mut num, mut den) = (DVec3::ZERO, 0.0);
        for (t, p) in s {
            num += (p.as_dvec3() - mp) * (t - mt);
            den += (t - mt) * (t - mt);
        }
        if den > 0.0 {
            self.estimated_velocity = (num / den).as_vec3();
        }
    }
}

/// The scene pose of a dead-reckoned state `dt` seconds on.
fn pose(frame: &Frame, s: &dr::State, dt: f64) -> (DVec3, DQuat) {
    let g = dr::extrapolate(s, dt);
    (frame.to_scene(g.location), DQuat::from_mat3(&frame.model_rotation(g.orientation)).normalize())
}

/// The time a PDU describes: its absolute timestamp when the clocks agree within 5 s, else its arrival.
fn pdu_time(raw: u32, arrival: f64, use_timestamps: bool) -> f64 {
    let (_, absolute) = codec::timestamp_to_seconds(raw);
    if use_timestamps && absolute {
        let t = codec::timestamp_to_unix(raw, arrival);
        if (t - arrival).abs() < 5.0 {
            return t;
        }
    }
    arrival
}

/// Which radio PDU a node reads or writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadioKind {
    Transmitter,
    Signal,
    Receiver,
}

impl RadioKind {
    pub fn of(node: &str) -> Option<Self> {
        Some(match node {
            "TransmitterPdu" => Self::Transmitter,
            "SignalPdu" => Self::Signal,
            "ReceiverPdu" => Self::Receiver,
            _ => return None,
        })
    }
}

/// A TransmitterPdu, SignalPdu or ReceiverPdu node.
#[derive(Debug, Clone, PartialEq)]
pub struct Radio {
    pub anim: Option<u32>,
    pub net: Net,
    /// The PDU it reads into or writes from (one of Transmitter, Signal, Receiver).
    pub pdu: Pdu,
    /// Transmitter: the antenna in scene space, and relative to the entity in model axes.
    pub antenna_location: Vec3,
    pub relative_antenna_location: Vec3,
    pub geo_coords: DVec3,
    /// Send at once: the state or the signal data changed.
    dirty: bool,
    pending: Option<(Pdu, f64)>,
    pub out: Vec<(&'static str, Out)>,
}

const TRANSMITTER_FIELDS: &[&str] = &[
    "antennaLocation",
    "relativeAntennaLocation",
    "geoCoords",
    "antennaPatternLength",
    "antennaPatternType",
    "cryptoKeyID",
    "cryptoSystem",
    "frequency",
    "inputSource",
    "lengthOfModulationParameters",
    "modulationTypeDetail",
    "modulationTypeMajor",
    "modulationTypeSpreadSpectrum",
    "modulationTypeSystem",
    "power",
    "radioEntityTypeCategory",
    "radioEntityTypeCountry",
    "radioEntityTypeDomain",
    "radioEntityTypeKind",
    "radioEntityTypeNomenclature",
    "radioEntityTypeNomenclatureVersion",
    "transmitFrequencyBandwidth",
    "transmitState",
];
const SIGNAL_FIELDS: &[&str] = &["encodingScheme", "tdlType", "sampleRate", "samples", "dataLength", "data"];
const RECEIVER_FIELDS: &[&str] = &[
    "receiverState",
    "receivedPower",
    "transmitterSiteID",
    "transmitterApplicationID",
    "transmitterEntityID",
    "transmitterRadioID",
];

impl Radio {
    pub fn new(kind: RadioKind) -> Self {
        Self {
            anim: None,
            net: Net::default(),
            pdu: match kind {
                RadioKind::Transmitter => Pdu::Transmitter(Default::default()),
                RadioKind::Signal => Pdu::Signal(Default::default()),
                RadioKind::Receiver => Pdu::Receiver(Default::default()),
            },
            antenna_location: Vec3::ZERO,
            relative_antenna_location: Vec3::ZERO,
            geo_coords: DVec3::ZERO,
            dirty: false,
            pending: None,
            out: Vec::new(),
        }
    }

    pub fn kind(&self) -> RadioKind {
        match self.pdu {
            Pdu::Transmitter(_) => RadioKind::Transmitter,
            Pdu::Signal(_) => RadioKind::Signal,
            _ => RadioKind::Receiver,
        }
    }

    /// Entity and radio ID.
    pub fn id(&self) -> (EntityId, u16) {
        match &self.pdu {
            Pdu::Transmitter(p) => (p.id, p.radio),
            Pdu::Signal(p) => (p.id, p.radio),
            Pdu::Receiver(p) => (p.id, p.radio),
            _ => Default::default(),
        }
    }

    fn id_mut(&mut self) -> (&mut EntityId, &mut u16) {
        match &mut self.pdu {
            Pdu::Transmitter(p) => (&mut p.id, &mut p.radio),
            Pdu::Signal(p) => (&mut p.id, &mut p.radio),
            Pdu::Receiver(p) => (&mut p.id, &mut p.radio),
            _ => unreachable!("a radio holds a radio PDU"),
        }
    }

    fn fields(&self) -> &'static [&'static str] {
        match self.kind() {
            RadioKind::Transmitter => TRANSMITTER_FIELDS,
            RadioKind::Signal => SIGNAL_FIELDS,
            RadioKind::Receiver => RECEIVER_FIELDS,
        }
    }

    pub fn get(&self, field: &str) -> Option<Out> {
        if let Some(v) = self.net.get(field) {
            return Some(v);
        }
        let (id, radio) = self.id();
        match field {
            "siteID" => return Some(Out::i(id.site)),
            "applicationID" => return Some(Out::i(id.application)),
            "entityID" => return Some(Out::i(id.entity)),
            "radioID" => return Some(Out::i(radio)),
            _ => {}
        }
        let f = |x: f32| Out::V(Value::Float(x));
        Some(match &self.pdu {
            Pdu::Transmitter(p) => match field {
                "antennaLocation" => Out::V(Value::Vec3(self.antenna_location)),
                "relativeAntennaLocation" => Out::V(Value::Vec3(self.relative_antenna_location)),
                "geoCoords" => Out::V(Value::Vec3d(self.geo_coords)),
                "antennaPatternLength" => Out::i(p.antenna_pattern.len() as i32),
                "antennaPatternType" => Out::i(p.antenna_pattern_type),
                "cryptoKeyID" => Out::i(p.crypto_key),
                "cryptoSystem" => Out::i(p.crypto_system),
                "frequency" => Out::i(p.frequency.min(i32::MAX as u64) as i64),
                "inputSource" => Out::i(p.input_source),
                "lengthOfModulationParameters" => Out::i(p.modulation_parameters.len() as i32),
                "modulationTypeDetail" => Out::i(p.modulation.detail),
                "modulationTypeMajor" => Out::i(p.modulation.major),
                "modulationTypeSpreadSpectrum" => Out::i(p.modulation.spread_spectrum),
                "modulationTypeSystem" => Out::i(p.modulation.system),
                "power" => f(p.power),
                "radioEntityTypeCategory" => Out::i(p.radio_type.category),
                "radioEntityTypeCountry" => Out::i(p.radio_type.country),
                "radioEntityTypeDomain" => Out::i(p.radio_type.domain),
                "radioEntityTypeKind" => Out::i(p.radio_type.kind),
                "radioEntityTypeNomenclature" => Out::i(p.radio_type.nomenclature),
                "radioEntityTypeNomenclatureVersion" => Out::i(p.radio_type.nomenclature_version),
                "transmitFrequencyBandwidth" => f(p.bandwidth),
                "transmitState" => Out::i(p.transmit_state),
                _ => return None,
            },
            Pdu::Signal(p) => match field {
                "encodingScheme" => Out::i(p.encoding_scheme),
                "tdlType" => Out::i(p.tdl_type),
                "sampleRate" => Out::i(p.sample_rate.min(i32::MAX as u32)),
                "samples" => Out::i(p.samples),
                "dataLength" => Out::i(p.data_length),
                "data" => Out::L(List::Int(p.data.iter().map(|&b| i32::from(b)).collect())),
                _ => return None,
            },
            Pdu::Receiver(p) => match field {
                "receiverState" => Out::i(p.receiver_state),
                "receivedPower" => f(p.received_power),
                "transmitterSiteID" => Out::i(p.transmitter.site),
                "transmitterApplicationID" => Out::i(p.transmitter.application),
                "transmitterEntityID" => Out::i(p.transmitter.entity),
                "transmitterRadioID" => Out::i(p.transmitter_radio),
                _ => return None,
            },
            _ => return None,
        })
    }

    pub fn set(&mut self, field: &str, v: Value, text: Option<&str>, list: Option<&List>) {
        if self.net.set(field, v, text, &mut self.out) {
            return;
        }
        let u16_of = |v: Value| v.int().map(|i| i.clamp(0, 65535) as u16);
        let u8_of = |v: Value| v.int().map(|i| i.clamp(0, 255) as u8);
        {
            let (id, radio) = self.id_mut();
            let done = match field {
                "siteID" => u16_of(v).map(|x| id.site = x),
                "applicationID" => u16_of(v).map(|x| id.application = x),
                "entityID" => u16_of(v).map(|x| id.entity = x),
                "radioID" => u16_of(v).map(|x| *radio = x),
                _ => None,
            };
            if done.is_some() {
                return;
            }
        }
        match &mut self.pdu {
            Pdu::Transmitter(p) => {
                let before = p.transmit_state;
                match field {
                    "antennaLocation" => _ = v.vec3().map(|x| self.antenna_location = x),
                    "relativeAntennaLocation" => _ = v.vec3().map(|x| self.relative_antenna_location = x),
                    "geoCoords" => _ = v.vec3d().map(|x| self.geo_coords = x),
                    "antennaPatternType" => _ = u16_of(v).map(|x| p.antenna_pattern_type = x),
                    "cryptoKeyID" => _ = u16_of(v).map(|x| p.crypto_key = x),
                    "cryptoSystem" => _ = u16_of(v).map(|x| p.crypto_system = x),
                    "frequency" => _ = v.int().map(|x| p.frequency = x.max(0) as u64),
                    "inputSource" => _ = u8_of(v).map(|x| p.input_source = x),
                    "modulationTypeDetail" => _ = u16_of(v).map(|x| p.modulation.detail = x),
                    "modulationTypeMajor" => _ = u16_of(v).map(|x| p.modulation.major = x),
                    "modulationTypeSpreadSpectrum" => _ = u16_of(v).map(|x| p.modulation.spread_spectrum = x),
                    "modulationTypeSystem" => _ = u16_of(v).map(|x| p.modulation.system = x),
                    "power" => _ = v.float().map(|x| p.power = x),
                    "radioEntityTypeCategory" => _ = u8_of(v).map(|x| p.radio_type.category = x),
                    "radioEntityTypeCountry" => _ = u16_of(v).map(|x| p.radio_type.country = x),
                    "radioEntityTypeDomain" => _ = u8_of(v).map(|x| p.radio_type.domain = x),
                    "radioEntityTypeKind" => _ = u8_of(v).map(|x| p.radio_type.kind = x),
                    "radioEntityTypeNomenclature" => _ = u16_of(v).map(|x| p.radio_type.nomenclature = x),
                    "radioEntityTypeNomenclatureVersion" => _ = u8_of(v).map(|x| p.radio_type.nomenclature_version = x),
                    "transmitFrequencyBandwidth" => _ = v.float().map(|x| p.bandwidth = x),
                    "transmitState" => _ = u8_of(v).map(|x| p.transmit_state = x),
                    _ => {}
                }
                self.dirty |= p.transmit_state != before;
            }
            Pdu::Signal(p) => match field {
                "encodingScheme" => _ = u16_of(v).map(|x| p.encoding_scheme = x),
                "tdlType" => _ = u16_of(v).map(|x| p.tdl_type = x),
                "sampleRate" => _ = v.int().map(|x| p.sample_rate = x.max(0) as u32),
                "samples" => _ = u16_of(v).map(|x| p.samples = x),
                "dataLength" => _ = u16_of(v).map(|x| p.data_length = x),
                "data" => {
                    if let Some(List::Int(d)) = list {
                        p.data = d.iter().take(8192).map(|&x| x as u8).collect();
                        self.dirty = true;
                    }
                }
                _ => {}
            },
            Pdu::Receiver(p) => {
                let before = p.receiver_state;
                match field {
                    "receiverState" => _ = u16_of(v).map(|x| p.receiver_state = x),
                    "receivedPower" => _ = v.float().map(|x| p.received_power = x),
                    "transmitterSiteID" => _ = u16_of(v).map(|x| p.transmitter.site = x),
                    "transmitterApplicationID" => _ = u16_of(v).map(|x| p.transmitter.application = x),
                    "transmitterEntityID" => _ = u16_of(v).map(|x| p.transmitter.entity = x),
                    "transmitterRadioID" => _ = u16_of(v).map(|x| p.transmitter_radio = x),
                    _ => {}
                }
                self.dirty |= p.receiver_state != before;
            }
            _ => {}
        }
    }

    fn apply(&mut self, pdu: Pdu, arrival: f64, frame: &Frame, use_timestamps: bool) {
        self.net.last_applied = arrival;
        let before: Vec<Option<Out>> = self.fields().iter().map(|f| self.get(f)).collect();
        if let Pdu::Transmitter(p) = &pdu {
            self.antenna_location = frame.to_scene(p.antenna_location).as_vec3();
            self.relative_antenna_location =
                (model_to_body().transpose() * p.relative_antenna_location.as_dvec3()).as_vec3();
            let (lat, lon, h) = Ellipsoid::WGS84.to_geodetic(p.antenna_location);
            self.geo_coords = DVec3::new(lat.to_degrees(), lon.to_degrees(), h);
        }
        let raw = pdu.header().timestamp;
        self.pdu = pdu;
        for (f, b) in self.fields().iter().zip(before) {
            let now = self.get(f);
            // Signal data is a stream: every PDU's data goes out, even when it repeats.
            if now != b || *f == "data" {
                if let Some(v) = now {
                    self.out.push((f, v));
                }
            }
        }
        self.out.push(("timestamp", Out::V(Value::Time(pdu_time(raw, arrival, use_timestamps)))));
        self.net.activate(true, &mut self.out);
    }

    fn encode(&self, frame: &Frame, header: codec::Header) -> Pdu {
        let mut pdu = self.pdu.clone();
        match &mut pdu {
            Pdu::Transmitter(p) => {
                p.header = header;
                p.antenna_location = frame.to_world(self.antenna_location.as_dvec3());
                p.relative_antenna_location = (model_to_body() * self.relative_antenna_location.as_dvec3()).as_vec3();
            }
            Pdu::Signal(p) => {
                p.header = header;
                if p.data_length == 0 {
                    p.data_length = (p.data.len() * 8).min(65535) as u16;
                }
            }
            Pdu::Receiver(p) => p.header = header,
            _ => {}
        }
        pdu
    }
}

/// A DISEntityTypeMapping: the entity types it matches (0 = any) and the model it draws.
#[derive(Debug, Clone)]
pub struct Mapping {
    /// kind, domain, country, category, subcategory, specific, extra.
    pub key: [u16; 7],
    pub model: Option<Arc<crate::Scene>>,
}

impl PartialEq for Mapping {
    fn eq(&self, o: &Self) -> bool {
        self.key == o.key
            && match (&self.model, &o.model) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (a, b) => a.is_none() && b.is_none(),
            }
    }
}

impl Mapping {
    fn score(&self, t: &EntityType) -> Option<usize> {
        let have = [
            u16::from(t.kind),
            u16::from(t.domain),
            t.country,
            u16::from(t.category),
            u16::from(t.subcategory),
            u16::from(t.specific),
            u16::from(t.extra),
        ];
        let mut n = 0;
        for (k, h) in self.key.iter().zip(have) {
            if *k != 0 {
                if *k != h {
                    return None;
                }
                n += 1;
            }
        }
        Some(n)
    }
}

/// A DISEntityManager.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Manager {
    pub anim: Option<u32>,
    /// The transform node its entities hang under.
    pub parent: u32,
    pub address: String,
    pub port: u16,
    /// 0 = any.
    pub site: u16,
    pub application: u16,
    pub mappings: Vec<Mapping>,
    /// Its entities: their EspduTransform (index into [`Dis::espdus`]).
    pub entities: BTreeMap<EntityId, u32>,
    /// How many came and went this frame (`addedEntities`, `removedEntities` go out once a frame).
    pub added: u32,
    pub removed: u32,
}

impl Manager {
    fn net(&self) -> Net {
        Net { address: self.address.clone(), port: self.port, ..Net::default() }
    }

    /// The best mapping: every non-zero field must match; the one with the most non-zero fields wins.
    pub fn pick(&self, t: &EntityType) -> Option<&Mapping> {
        let mut best: Option<(&Mapping, usize)> = None;
        for m in &self.mappings {
            if let Some(s) = m.score(t) {
                if best.is_none_or(|(_, b)| s > b) {
                    best = Some((m, s));
                }
            }
        }
        best.map(|(m, _)| m)
    }
}

/// Counters, for hosts and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Stats {
    pub received: u64,
    pub decoded: u64,
    pub errors: u64,
    pub unmatched: u64,
    pub dropped: u64,
    pub sent: u64,
    pub added: u64,
    pub removed: u64,
}

/// The DIS state of a scene.
#[derive(Debug, Clone, PartialEq)]
pub struct Dis {
    pub espdus: Vec<Espdu>,
    pub radios: Vec<Radio>,
    pub managers: Vec<Manager>,
    pub frame: Frame,
    /// Seconds without a PDU before a reader goes inactive (a manager's entity is removed then).
    pub heartbeat: f64,
    /// PDU time of the last step.
    pub now: f64,
    /// Seconds over which a reader glides from where it was shown to where a new PDU puts it (0 jumps).
    pub smoothing: f64,
    /// A writer sends when its dead reckoning is off by more than this…
    pub threshold_metres: f64,
    pub threshold_radians: f64,
    /// …but no sooner than this after its last PDU.
    pub min_interval: f64,
    /// Trust absolute PDU timestamps within 5 s of arrival.
    pub use_timestamps: bool,
    /// The exercise writers send in; readers take any unless [`Dis::only_exercise`] is set.
    pub exercise: u8,
    pub only_exercise: bool,
    /// Added to scene time to get the time PDUs carry (the host sets it to the wall clock).
    pub clock_offset: f64,
    pub inbox: Vec<(Packet, bool)>,
    pub outbox: Vec<Packet>,
    pub stats: Stats,
}

impl Default for Dis {
    fn default() -> Self {
        Self {
            espdus: Vec::new(),
            radios: Vec::new(),
            managers: Vec::new(),
            frame: Frame::default(),
            heartbeat: 12.0,
            now: 0.0,
            smoothing: 0.4,
            threshold_metres: 1.0,
            threshold_radians: 3f64.to_radians(),
            min_interval: 0.05,
            use_timestamps: true,
            exercise: 1,
            only_exercise: false,
            clock_offset: 0.0,
            inbox: Vec::new(),
            outbox: Vec::new(),
            stats: Stats::default(),
        }
    }
}

fn header(exercise: u8, pdu_type: u8, now: f64) -> codec::Header {
    codec::Header::new(pdu_type, exercise, codec::seconds_to_timestamp(now.rem_euclid(3600.0), true))
}

/// A new entity a manager must make (the scene does that: it splices the model in).
#[derive(Debug, Clone, PartialEq)]
pub struct Spawn {
    pub manager: u32,
    pub pdu: EntityState,
    pub arrival: f64,
    pub channel: Option<(String, u16)>,
}

impl Dis {
    pub fn is_empty(&self) -> bool {
        self.espdus.is_empty() && self.radios.is_empty() && self.managers.is_empty()
    }

    /// Take in the DIS nodes of a scene spliced into this one (an Inline): node, switch and event-graph
    /// indices shift by these offsets. The child's frame gives way to ours.
    pub fn absorb(&mut self, child: &Dis, nodes: u32, switches: u32, anim: u32) {
        let base = self.espdus.len() as u32;
        let managers = self.managers.len() as u32;
        self.espdus.extend(child.espdus.iter().map(|e| Espdu {
            nodes: e.nodes.iter().map(|n| n + nodes).collect(),
            anim: e.anim.map(|a| a + anim),
            spawned: e.spawned.map(|(m, s)| (m + managers, s + switches)),
            ..e.clone()
        }));
        self.radios.extend(child.radios.iter().map(|r| Radio { anim: r.anim.map(|a| a + anim), ..r.clone() }));
        self.managers.extend(child.managers.iter().map(|m| Manager {
            anim: m.anim.map(|a| a + anim),
            parent: m.parent + nodes,
            entities: m.entities.iter().map(|(k, v)| (*k, v + base)).collect(),
            ..m.clone()
        }));
    }

    /// Queue one datagram, as it arrived on `channel` (address, port), or on no channel in particular.
    pub fn receive(&mut self, bytes: &[u8], channel: Option<(&str, u16)>) {
        if self.inbox.len() >= MAX_QUEUE {
            self.inbox.remove(0);
            self.stats.dropped += 1;
        }
        let (address, port, any) = match channel {
            Some((a, p)) => (a.to_owned(), p, false),
            None => (String::new(), 0, true),
        };
        self.inbox.push((Packet { bytes: bytes.to_vec(), address, port }, any));
    }

    /// Every (address, port) the scene's DIS nodes name: what a host should listen on.
    pub fn channels(&self) -> Vec<(String, u16)> {
        let mut v: Vec<(String, u16)> = self
            .espdus
            .iter()
            .filter(|e| e.spawned.is_none())
            .map(|e| e.net.destination())
            .chain(self.radios.iter().map(|r| r.net.destination()))
            .chain(self.managers.iter().map(|m| m.net().destination()))
            .collect();
        v.sort();
        v.dedup();
        v
    }

    /// The channels a host must listen on: those of the nodes that read (readers and managers).
    pub fn listen_channels(&self) -> Vec<(String, u16)> {
        let mut v: Vec<(String, u16)> = self
            .espdus
            .iter()
            .filter(|e| e.spawned.is_none() && e.net.mode == Mode::Reader)
            .map(|e| e.net.destination())
            .chain(self.radios.iter().filter(|r| r.net.mode == Mode::Reader).map(|r| r.net.destination()))
            .chain(self.managers.iter().map(|m| m.net().destination()))
            .collect();
        v.sort();
        v.dedup();
        v
    }

    fn send(&mut self, net: &mut Net, pdu: &Pdu) {
        let Ok(bytes) = codec::encode(pdu) else {
            self.stats.errors += 1;
            return;
        };
        let (address, port) = net.destination();
        if self.outbox.len() >= MAX_QUEUE {
            self.outbox.remove(0);
            self.stats.dropped += 1;
        }
        self.outbox.push(Packet { bytes, address, port });
        net.written += 1;
        net.last_write = net.last_write.max(0.0);
        self.stats.sent += 1;
    }

    fn header(&self, pdu_type: u8, now: f64) -> codec::Header {
        header(self.exercise, pdu_type, now)
    }

    /// Decode the inbox and hand each PDU to the nodes it is for. Returns the entities managers must create.
    pub fn read_inbox(&mut self, now: f64) -> Vec<Spawn> {
        let mut spawns = Vec::new();
        for (packet, any) in std::mem::take(&mut self.inbox) {
            self.stats.received += 1;
            let channel = (!any).then_some((packet.address.as_str(), packet.port));
            let pdu = match codec::decode(&packet.bytes) {
                Ok(p) => p,
                Err(_) => {
                    self.stats.errors += 1;
                    continue;
                }
            };
            if self.only_exercise && pdu.header().exercise != self.exercise {
                continue;
            }
            self.stats.decoded += 1;
            if !self.dispatch(pdu, channel, now, &mut spawns) {
                self.stats.unmatched += 1;
            }
        }
        spawns
    }

    fn dispatch(&mut self, pdu: Pdu, channel: Option<(&str, u16)>, now: f64, spawns: &mut Vec<Spawn>) -> bool {
        let frame = self.frame;
        let readers = |e: &Espdu| e.net.mode == Mode::Reader && e.net.enabled && e.net.hears(channel);
        let mut matched = false;
        match pdu {
            Pdu::EntityState(es) => {
                let mut declared = false;
                for e in self.espdus.iter_mut().filter(|e| e.pdu.id == es.id && !e.retired) {
                    declared = true;
                    if readers(e) {
                        e.net.last_heard = now;
                        e.net.received += 1;
                        e.pending = Some((es.clone(), now));
                        matched = true;
                    }
                }
                if !declared {
                    for (i, m) in self.managers.iter().enumerate() {
                        let fits = (m.site == 0 || m.site == es.id.site)
                            && (m.application == 0 || m.application == es.id.application);
                        if fits && m.net().hears(channel) && m.entities.len() < MAX_ENTITIES {
                            spawns.push(Spawn {
                                manager: i as u32,
                                pdu: es.clone(),
                                arrival: now,
                                channel: channel.map(|(a, p)| (a.to_owned(), p)),
                            });
                            matched = true;
                            // One manager makes it; the next PDU finds it declared.
                            break;
                        }
                    }
                }
            }
            Pdu::Fire(f) => {
                for e in self.espdus.iter_mut().filter(|e| e.pdu.id == f.firing && readers(e)) {
                    let m = &mut e.munition;
                    m.munition = f.munition_id;
                    m.event = f.event;
                    m.fire_mission_index = f.fire_mission_index as i32;
                    m.start = frame.to_scene(f.location).as_vec3();
                    m.end = (frame.to_scene(f.location)
                        + frame.vector_to_scene(f.velocity.as_dvec3()).normalize_or_zero() * f64::from(f.range))
                    .as_vec3();
                    m.quantity = i32::from(f.descriptor.quantity);
                    m.rate = i32::from(f.descriptor.rate);
                    m.warhead = i32::from(f.descriptor.warhead);
                    m.fuse = i32::from(f.descriptor.fuse);
                    m.range = f.range;
                    for name in [
                        "munitionSiteID",
                        "munitionApplicationID",
                        "munitionEntityID",
                        "munitionStartPoint",
                        "munitionEndPoint",
                        "munitionQuantity",
                        "firingRate",
                        "firingRange",
                        "fireMissionIndex",
                        "warhead",
                        "fuse",
                        "eventSiteID",
                        "eventApplicationID",
                        "eventNumber",
                    ] {
                        if let Some(v) = e.get(name) {
                            e.out.push((name, v));
                        }
                    }
                    e.out.push(("firedTime", Out::V(Value::Time(now))));
                    matched = true;
                }
            }
            Pdu::Detonation(d) => {
                for e in self.espdus.iter_mut().filter(|e| e.pdu.id == d.firing && readers(e)) {
                    let m = &mut e.munition;
                    m.detonation_location = frame.to_scene(d.location).as_vec3();
                    m.detonation_relative_location =
                        (model_to_body().transpose() * d.location_in_entity.as_dvec3()).as_vec3();
                    m.detonation_result = i32::from(d.result);
                    m.event = d.event;
                    for name in ["detonationLocation", "detonationRelativeLocation", "detonationResult"] {
                        if let Some(v) = e.get(name) {
                            e.out.push((name, v));
                        }
                    }
                    e.out.push(("isDetonated", Out::V(Value::Bool(true))));
                    e.out.push(("detonateTime", Out::V(Value::Time(now))));
                    matched = true;
                }
            }
            Pdu::Collision(c) => {
                for e in self.espdus.iter_mut().filter(|e| e.pdu.id == c.issuing && readers(e)) {
                    e.munition.collision_type = i32::from(c.collision_type);
                    e.out.push(("collisionType", Out::i(c.collision_type)));
                    e.out.push(("isCollided", Out::V(Value::Bool(true))));
                    e.out.push(("collideTime", Out::V(Value::Time(now))));
                    matched = true;
                }
            }
            // A manager's entity that is told to go goes now rather than at its heartbeat timeout.
            Pdu::RemoveEntity(r) => {
                for e in self.espdus.iter_mut().filter(|e| e.spawned.is_some() && e.pdu.id == r.receiving) {
                    e.net.last_heard = f64::NEG_INFINITY;
                    matched = true;
                }
            }
            Pdu::Transmitter(_) | Pdu::Signal(_) | Pdu::Receiver(_) => {
                let (kind, id, radio) = match &pdu {
                    Pdu::Transmitter(p) => (RadioKind::Transmitter, p.id, p.radio),
                    Pdu::Signal(p) => (RadioKind::Signal, p.id, p.radio),
                    Pdu::Receiver(p) => (RadioKind::Receiver, p.id, p.radio),
                    _ => unreachable!(),
                };
                for r in self.radios.iter_mut() {
                    if r.kind() != kind || r.id() != (id, radio) {
                        continue;
                    }
                    if r.net.mode != Mode::Reader || !r.net.enabled || !r.net.hears(channel) {
                        continue;
                    }
                    r.net.last_heard = now;
                    r.net.received += 1;
                    matched = true;
                    // Signal PDUs are a stream: each is applied as it comes. The others wait for readInterval.
                    if kind == RadioKind::Signal {
                        r.apply(pdu.clone(), now, &frame, self.use_timestamps);
                    } else {
                        r.pending = Some((pdu.clone(), now));
                    }
                }
            }
            Pdu::Other(_) => {}
        }
        matched
    }

    /// One frame at `now` (PDU time): apply readers' PDUs, time out silent ones, dead-reckon, let writers send.
    /// Returns the transform poses to set: (espdu index, translation, rotation). Managers' entities that time
    /// out are listed in the second vector (espdu index), for the scene to hide.
    pub fn tick(&mut self, now: f64) -> (Vec<(u32, Vec3, Quat)>, Vec<u32>) {
        let mut poses = Vec::new();
        let mut gone = Vec::new();
        let frame = self.frame;
        let (smoothing, heartbeat, use_ts) = (self.smoothing, self.heartbeat, self.use_timestamps);
        let exercise = self.exercise;
        for i in 0..self.espdus.len() {
            let e = &mut self.espdus[i];
            e.net.announce(&mut e.out);
            if e.retired {
                continue;
            }
            match e.net.mode {
                Mode::Reader => {
                    if e.pending.is_some() && now - e.net.last_applied >= e.net.read_interval {
                        e.apply(&frame, now, smoothing, use_ts);
                    }
                    if e.net.active && now - e.net.last_heard > heartbeat {
                        e.net.activate(false, &mut e.out);
                        e.state = None;
                        e.blend = None;
                        e.shown = None;
                        if e.spawned.is_some() {
                            gone.push(i as u32);
                            continue;
                        }
                    }
                    if e.net.active {
                        if let Some((p, r)) = e.reckon(&frame, now, smoothing) {
                            e.translation = p.as_vec3();
                            e.rotation = r.as_quat().normalize();
                            poses.push((i as u32, e.translation, e.rotation));
                            if e.anim.is_some() {
                                e.out.push(("translation", Out::V(Value::Vec3(e.translation))));
                                e.out.push(("rotation", Out::V(Value::Rotation(e.rotation))));
                            }
                        }
                    }
                }
                Mode::Writer if e.net.enabled => {
                    e.sample(now);
                    let truth = e.truth(&frame);
                    let since = now - e.net.last_write;
                    let drifted = e.sent.as_ref().is_some_and(|(s, t)| {
                        let g = dr::extrapolate(s, now - t);
                        g.location.distance(truth.location) > self.threshold_metres
                            || dr::angle_between(g.orientation, truth.orientation) > self.threshold_radians
                    });
                    let due = e.sent.is_none()
                        || (e.net.write_interval > 0.0 && since >= e.net.write_interval)
                        || (drifted && since >= self.min_interval);
                    if due {
                        let mut pdu = e.pdu.clone();
                        pdu.header = self.header(codec::pdu_type::ENTITY_STATE, now);
                        pdu.alternative_type = pdu.entity_type;
                        pdu.location = truth.location;
                        pdu.linear_velocity = truth.velocity.as_vec3();
                        pdu.dead_reckoning.linear_acceleration = truth.acceleration.as_vec3();
                        pdu.dead_reckoning.angular_velocity = Vec3::ZERO;
                        let (psi, theta, phi) = dr::matrix_to_euler(truth.orientation);
                        pdu.orientation = codec::Euler { psi: psi as f32, theta: theta as f32, phi: phi as f32 };
                        // What a receiver will reckon from: the PDU as it travels, in f32 where the PDU is.
                        let mut sent = truth;
                        sent.velocity = pdu.linear_velocity.as_dvec3();
                        sent.acceleration = pdu.dead_reckoning.linear_acceleration.as_dvec3();
                        sent.orientation = dr::euler_to_matrix(
                            f64::from(pdu.orientation.psi),
                            f64::from(pdu.orientation.theta),
                            f64::from(pdu.orientation.phi),
                        );
                        let e = &mut self.espdus[i];
                        e.sent = Some((sent, now));
                        let (lat, lon, h) = Ellipsoid::WGS84.to_geodetic(truth.location);
                        e.geo_coords = DVec3::new(lat.to_degrees(), lon.to_degrees(), h);
                        let mut net = std::mem::take(&mut e.net);
                        self.send(&mut net, &Pdu::EntityState(pdu));
                        net.last_write = now;
                        let e = &mut self.espdus[i];
                        e.net = net;
                        e.out.push(("timestamp", Out::V(Value::Time(now))));
                        e.net.activate(true, &mut e.out);
                    }
                    let e = &mut self.espdus[i];
                    if std::mem::take(&mut e.fire) {
                        let m = e.munition.clone();
                        let start = frame.to_world(m.start.as_dvec3());
                        let end = frame.to_world(m.end.as_dvec3());
                        let fire = codec::Fire {
                            header: header(exercise, codec::pdu_type::FIRE, now),
                            firing: e.pdu.id,
                            target: EntityId::default(),
                            munition_id: m.munition,
                            event: m.event,
                            fire_mission_index: m.fire_mission_index.max(0) as u32,
                            location: start,
                            descriptor: codec::MunitionDescriptor {
                                munition: EntityType::default(),
                                warhead: m.warhead.clamp(0, 65535) as u16,
                                fuse: m.fuse.clamp(0, 65535) as u16,
                                quantity: m.quantity.clamp(0, 65535) as u16,
                                rate: m.rate.clamp(0, 65535) as u16,
                            },
                            velocity: (end - start).normalize_or_zero().as_vec3() * 100.0,
                            range: if m.range > 0.0 { m.range } else { start.distance(end) as f32 },
                        };
                        let mut net = std::mem::take(&mut e.net);
                        self.send(&mut net, &Pdu::Fire(fire));
                        let e = &mut self.espdus[i];
                        e.net = net;
                        e.out.push(("firedTime", Out::V(Value::Time(now))));
                    }
                }
                _ => {}
            }
        }
        for i in 0..self.radios.len() {
            let r = &mut self.radios[i];
            r.net.announce(&mut r.out);
            match r.net.mode {
                Mode::Reader => {
                    if let Some((pdu, arrival)) = r.pending.take() {
                        if now - r.net.last_applied >= r.net.read_interval {
                            r.apply(pdu, arrival, &frame, use_ts);
                        } else {
                            r.pending = Some((pdu, arrival));
                        }
                    }
                    if r.net.active && now - r.net.last_heard > heartbeat {
                        r.net.activate(false, &mut r.out);
                    }
                }
                Mode::Writer if r.net.enabled => {
                    let due = if r.kind() == RadioKind::Signal {
                        r.dirty
                    } else {
                        r.dirty
                            || r.net.last_write == f64::NEG_INFINITY
                            || (r.net.write_interval > 0.0 && now - r.net.last_write >= r.net.write_interval)
                    };
                    if due {
                        r.dirty = false;
                        let t = match r.kind() {
                            RadioKind::Transmitter => codec::pdu_type::TRANSMITTER,
                            RadioKind::Signal => codec::pdu_type::SIGNAL,
                            RadioKind::Receiver => codec::pdu_type::RECEIVER,
                        };
                        let pdu = r.encode(&frame, header(exercise, t, now));
                        let mut net = std::mem::take(&mut self.radios[i].net);
                        self.send(&mut net, &pdu);
                        net.last_write = now;
                        let r = &mut self.radios[i];
                        r.net = net;
                        r.out.push(("timestamp", Out::V(Value::Time(now))));
                        r.net.activate(true, &mut r.out);
                    }
                }
                _ => {}
            }
        }
        (poses, gone)
    }

    /// Events waiting for the cascade: (event-graph node, field, value).
    pub fn take_events(&mut self) -> Vec<(u32, &'static str, Out)> {
        let mut v = Vec::new();
        for (anim, out) in self
            .espdus
            .iter_mut()
            .map(|e| (e.anim, &mut e.out))
            .chain(self.radios.iter_mut().map(|r| (r.anim, &mut r.out)))
        {
            let out = std::mem::take(out);
            if let Some(a) = anim {
                v.extend(out.into_iter().map(|(f, x)| (a, f, x)));
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_round_trips_model_rotations() {
        let f = Frame::local(36.6, -122.5, 0.0);
        let q = DQuat::from_axis_angle(DVec3::new(0.3, 1.0, -0.2).normalize(), 1.1);
        let m = DMat3::from_quat(q);
        let back = f.model_rotation(f.world_to_body(m));
        assert!(dr::angle_between(m, back) < 1e-12);
        // A model with no turn faces east (+x) level: its body x is east, body z is down.
        let r = f.world_to_body(DMat3::IDENTITY);
        let east = f.vector_to_world(DVec3::X);
        let up = f.vector_to_world(DVec3::Y);
        assert!((r * east - DVec3::X).length() < 1e-12);
        assert!((r * up - DVec3::NEG_Z).length() < 1e-12);
    }

    #[test]
    fn mapping_prefers_the_most_specific_match() {
        let m = |key: [u16; 7]| Mapping { key, model: None };
        let mgr = Manager {
            mappings: vec![m([0; 7]), m([1, 2, 0, 0, 0, 0, 0]), m([1, 2, 225, 0, 0, 0, 0])],
            ..Default::default()
        };
        let t = EntityType { kind: 1, domain: 2, country: 225, ..Default::default() };
        assert_eq!(mgr.pick(&t).unwrap().key[2], 225);
        let t = EntityType { kind: 1, domain: 2, country: 13, ..Default::default() };
        assert_eq!(mgr.pick(&t).unwrap().key, [1, 2, 0, 0, 0, 0, 0]);
        let t = EntityType { kind: 3, ..Default::default() };
        assert_eq!(mgr.pick(&t).unwrap().key, [0; 7]);
    }

    #[test]
    fn channels() {
        let mut n = Net::default();
        assert!(n.hears(Some(("239.1.2.3", 3000))));
        n.port = 3001;
        assert!(!n.hears(Some(("239.1.2.3", 3000))));
        n.address = "239.1.2.4".into();
        assert!(!n.hears(Some(("239.1.2.3", 3001))));
        assert!(n.hears(Some(("239.1.2.4", 3001))));
        assert!(n.hears(None));
    }
}
