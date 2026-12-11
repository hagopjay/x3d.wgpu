//! IEEE 1278.1 (DIS) protocol data units: decode and encode, DIS 6 and DIS 7 headers.
//!
//! 🎨 A PDU is a big-endian record: a 12-octet header (version, exercise, type, family, timestamp, length,
//! then padding in DIS 6 or a status octet and padding in DIS 7), then fields at fixed offsets, then any
//! variable-length tail whose count sits earlier in the record. Every decoder here checks each read
//! against the octets it was given, so a short or hostile datagram is an `Err`, never a panic.
//!
//! Covered: Entity State (1), Fire (2), Detonation (3), Collision (4), Remove Entity (12), Transmitter (25),
//! Signal (26) and Receiver (27). Any other type decodes to [`Pdu::Other`] with its header.
//!
//! Ported from the live DIS demo's `dis-codec.js` (which was checked field by field against opendis 1.1.0 and
//! open-dis 1.3.6), with Fire, Detonation, Collision and Remove Entity added from the standard's field tables.

use glam::{DVec3, Vec3};

pub const HEADER_LENGTH: usize = 12;
pub const ESPDU_FIXED_LENGTH: usize = 144;
pub const FIRE_LENGTH: usize = 96;
pub const DETONATION_FIXED_LENGTH: usize = 104;
pub const COLLISION_LENGTH: usize = 60;
pub const REMOVE_ENTITY_LENGTH: usize = 28;
pub const TRANSMITTER_FIXED_LENGTH: usize = 104;
pub const SIGNAL_FIXED_LENGTH: usize = 32;
pub const RECEIVER_LENGTH: usize = 36;

/// PDU types this codec reads and writes.
pub mod pdu_type {
    pub const ENTITY_STATE: u8 = 1;
    pub const FIRE: u8 = 2;
    pub const DETONATION: u8 = 3;
    pub const COLLISION: u8 = 4;
    pub const REMOVE_ENTITY: u8 = 12;
    pub const TRANSMITTER: u8 = 25;
    pub const SIGNAL: u8 = 26;
    pub const RECEIVER: u8 = 27;
}

/// Protocol families, by PDU type.
pub fn family(pdu_type: u8) -> u8 {
    match pdu_type {
        1 | 4 => 1,
        2 | 3 => 2,
        12 => 5,
        25..=27 => 4,
        _ => 0,
    }
}

/// One timestamp unit: 3600 s / 2³¹. The low bit says absolute (UTC) or relative; the upper 31 bits count
/// units since the top of the hour.
pub const TIMESTAMP_UNIT: f64 = 3600.0 / 2_147_483_648.0;

/// The timestamp for `seconds` past the hour.
pub fn seconds_to_timestamp(seconds_past_hour: f64, absolute: bool) -> u32 {
    let s = seconds_past_hour.rem_euclid(3600.0);
    let mut units = (s / TIMESTAMP_UNIT).round() as u64;
    if units >= 1 << 31 {
        units = 0;
    }
    (units as u32) << 1 | u32::from(absolute)
}

/// Seconds past the hour, and whether the stamp is absolute.
pub fn timestamp_to_seconds(raw: u32) -> (f64, bool) {
    (f64::from(raw >> 1) * TIMESTAMP_UNIT, raw & 1 == 1)
}

/// A timestamp as seconds since 1970, attached to the hour nearest `now`.
pub fn timestamp_to_unix(raw: u32, now: f64) -> f64 {
    let (s, _) = timestamp_to_seconds(raw);
    let mut t = (now / 3600.0).floor() * 3600.0 + s;
    if t - now > 1800.0 {
        t -= 3600.0;
    } else if now - t > 1800.0 {
        t += 3600.0;
    }
    t
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum DecodeError {
    #[error("PDU is truncated: need {need} octets at offset {at}, have {have}")]
    Truncated { need: usize, at: usize, have: usize },
    #[error("unsupported DIS protocol version {0}")]
    Version(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Header {
    pub version: u8,
    pub exercise: u8,
    pub pdu_type: u8,
    pub family: u8,
    pub timestamp: u32,
    pub length: u16,
    /// DIS 7 only (0 in DIS 6).
    pub status: u8,
}

impl Header {
    /// A DIS 7 header for `pdu_type` (length and family are filled in when encoding).
    pub fn new(pdu_type: u8, exercise: u8, timestamp: u32) -> Self {
        Self { version: 7, exercise, pdu_type, family: family(pdu_type), timestamp, length: 0, status: 0 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
pub struct EntityId {
    pub site: u16,
    pub application: u16,
    pub entity: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct EntityType {
    pub kind: u8,
    pub domain: u8,
    pub country: u16,
    pub category: u8,
    pub subcategory: u8,
    pub specific: u8,
    pub extra: u8,
}

/// An articulated part (record type 0) or an attached part (record type 1); 16 octets either way.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VariableParameter {
    pub record_type: u8,
    pub change_indicator: u8,
    pub part_attached_to: u16,
    pub parameter_type: u32,
    /// The value of an articulated part (0 for an attached part).
    pub value: f32,
    /// The type of an attached part.
    pub attached: Option<EntityType>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct DeadReckoningParameters {
    pub algorithm: u8,
    pub other: [u8; 15],
    pub linear_acceleration: Vec3,
    pub angular_velocity: Vec3,
}

/// DIS Euler angles: ψ about z, then θ about the new y, then φ about the new x (radians).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Euler {
    pub psi: f32,
    pub theta: f32,
    pub phi: f32,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct EntityState {
    pub header: Header,
    pub id: EntityId,
    pub force: u8,
    pub entity_type: EntityType,
    pub alternative_type: EntityType,
    pub linear_velocity: Vec3,
    /// Geocentric (ECEF) metres.
    pub location: DVec3,
    pub orientation: Euler,
    pub appearance: u32,
    pub dead_reckoning: DeadReckoningParameters,
    pub marking_charset: u8,
    pub marking: String,
    pub capabilities: u32,
    pub parameters: Vec<VariableParameter>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EventId {
    pub site: u16,
    pub application: u16,
    pub event: u16,
}

/// What was fired: the munition type, warhead, fuse, quantity and rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MunitionDescriptor {
    pub munition: EntityType,
    pub warhead: u16,
    pub fuse: u16,
    pub quantity: u16,
    pub rate: u16,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Fire {
    pub header: Header,
    pub firing: EntityId,
    pub target: EntityId,
    pub munition_id: EntityId,
    pub event: EventId,
    pub fire_mission_index: u32,
    pub location: DVec3,
    pub descriptor: MunitionDescriptor,
    pub velocity: Vec3,
    pub range: f32,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Detonation {
    pub header: Header,
    pub firing: EntityId,
    pub target: EntityId,
    pub munition_id: EntityId,
    pub event: EventId,
    pub velocity: Vec3,
    pub location: DVec3,
    pub descriptor: MunitionDescriptor,
    /// Where on the target, in its body coordinates.
    pub location_in_entity: Vec3,
    pub result: u8,
    pub parameters: Vec<VariableParameter>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Collision {
    pub header: Header,
    pub issuing: EntityId,
    pub colliding: EntityId,
    pub event: EventId,
    pub collision_type: u8,
    pub velocity: Vec3,
    pub mass: f32,
    /// In the issuing entity's body coordinates.
    pub location: Vec3,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct RemoveEntity {
    pub header: Header,
    pub originating: EntityId,
    pub receiving: EntityId,
    pub request_id: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RadioType {
    pub kind: u8,
    pub domain: u8,
    pub country: u16,
    pub category: u8,
    pub nomenclature_version: u8,
    pub nomenclature: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Modulation {
    pub spread_spectrum: u16,
    pub major: u16,
    pub detail: u16,
    pub system: u16,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Transmitter {
    pub header: Header,
    pub id: EntityId,
    pub radio: u16,
    pub radio_type: RadioType,
    pub transmit_state: u8,
    pub input_source: u8,
    /// DIS 7: the count of variable transmitter parameter records (padding in DIS 6).
    pub variable_count: u16,
    pub antenna_location: DVec3,
    pub relative_antenna_location: Vec3,
    pub antenna_pattern_type: u16,
    /// Hertz, all 64 bits (X3D's `frequency` is SFInt32; see the runtime).
    pub frequency: u64,
    pub bandwidth: f32,
    pub power: f32,
    pub modulation: Modulation,
    pub crypto_system: u16,
    pub crypto_key: u16,
    pub modulation_parameters: Vec<u8>,
    pub antenna_pattern: Vec<u8>,
    /// DIS 7 records, kept as octets.
    pub variable_parameters: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Signal {
    pub header: Header,
    pub id: EntityId,
    pub radio: u16,
    pub encoding_scheme: u16,
    pub tdl_type: u16,
    pub sample_rate: u32,
    /// Bits of `data` that count.
    pub data_length: u16,
    pub samples: u16,
    pub data: Vec<u8>,
}

impl Signal {
    /// The encoding class (0 audio, 1 raw binary, 2 application-specific, 3 database index).
    pub fn encoding_class(&self) -> u16 {
        self.encoding_scheme >> 14
    }
    /// For audio: 1 = 8-bit µ-law, 4 = 16-bit linear PCM big-endian, …
    pub fn encoding_type(&self) -> u16 {
        self.encoding_scheme & 0x3fff
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Receiver {
    pub header: Header,
    pub id: EntityId,
    pub radio: u16,
    pub receiver_state: u16,
    pub received_power: f32,
    pub transmitter: EntityId,
    pub transmitter_radio: u16,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Pdu {
    EntityState(EntityState),
    Fire(Fire),
    Detonation(Detonation),
    Collision(Collision),
    RemoveEntity(RemoveEntity),
    Transmitter(Transmitter),
    Signal(Signal),
    Receiver(Receiver),
    /// A type this codec does not read.
    Other(Header),
}

impl Pdu {
    pub fn header(&self) -> &Header {
        match self {
            Pdu::EntityState(p) => &p.header,
            Pdu::Fire(p) => &p.header,
            Pdu::Detonation(p) => &p.header,
            Pdu::Collision(p) => &p.header,
            Pdu::RemoveEntity(p) => &p.header,
            Pdu::Transmitter(p) => &p.header,
            Pdu::Signal(p) => &p.header,
            Pdu::Receiver(p) => &p.header,
            Pdu::Other(h) => h,
        }
    }
}

// ---- reading -------------------------------------------------------------------------------------------------

struct Reader<'a> {
    b: &'a [u8],
    o: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], DecodeError> {
        if self.b.len() - self.o < n {
            return Err(DecodeError::Truncated { need: n, at: self.o, have: self.b.len() - self.o });
        }
        let s = &self.b[self.o..self.o + n];
        self.o += n;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N], DecodeError> {
        Ok(self.take(N)?.try_into().expect("take gave N octets"))
    }
    fn u8(&mut self) -> Result<u8, DecodeError> {
        Ok(self.arr::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16, DecodeError> {
        Ok(u16::from_be_bytes(self.arr()?))
    }
    fn u32(&mut self) -> Result<u32, DecodeError> {
        Ok(u32::from_be_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Result<u64, DecodeError> {
        Ok(u64::from_be_bytes(self.arr()?))
    }
    fn f32(&mut self) -> Result<f32, DecodeError> {
        Ok(f32::from_be_bytes(self.arr()?))
    }
    fn f64(&mut self) -> Result<f64, DecodeError> {
        Ok(f64::from_be_bytes(self.arr()?))
    }
    fn vec3f(&mut self) -> Result<Vec3, DecodeError> {
        Ok(Vec3::new(self.f32()?, self.f32()?, self.f32()?))
    }
    fn vec3d(&mut self) -> Result<DVec3, DecodeError> {
        Ok(DVec3::new(self.f64()?, self.f64()?, self.f64()?))
    }
    fn left(&self) -> usize {
        self.b.len() - self.o
    }
    fn header(&mut self) -> Result<Header, DecodeError> {
        let mut h = Header {
            version: self.u8()?,
            exercise: self.u8()?,
            pdu_type: self.u8()?,
            family: self.u8()?,
            timestamp: self.u32()?,
            length: self.u16()?,
            status: 0,
        };
        if h.version >= 7 {
            h.status = self.u8()?;
            self.u8()?;
        } else {
            self.u16()?;
        }
        Ok(h)
    }
    fn id(&mut self) -> Result<EntityId, DecodeError> {
        Ok(EntityId { site: self.u16()?, application: self.u16()?, entity: self.u16()? })
    }
    fn event(&mut self) -> Result<EventId, DecodeError> {
        Ok(EventId { site: self.u16()?, application: self.u16()?, event: self.u16()? })
    }
    fn entity_type(&mut self) -> Result<EntityType, DecodeError> {
        Ok(EntityType {
            kind: self.u8()?,
            domain: self.u8()?,
            country: self.u16()?,
            category: self.u8()?,
            subcategory: self.u8()?,
            specific: self.u8()?,
            extra: self.u8()?,
        })
    }
    fn descriptor(&mut self) -> Result<MunitionDescriptor, DecodeError> {
        Ok(MunitionDescriptor {
            munition: self.entity_type()?,
            warhead: self.u16()?,
            fuse: self.u16()?,
            quantity: self.u16()?,
            rate: self.u16()?,
        })
    }
    fn parameter(&mut self) -> Result<VariableParameter, DecodeError> {
        let mut p = VariableParameter {
            record_type: self.u8()?,
            change_indicator: self.u8()?,
            part_attached_to: self.u16()?,
            parameter_type: self.u32()?,
            ..Default::default()
        };
        if p.record_type == 1 {
            p.attached = Some(self.entity_type()?);
        } else {
            p.value = self.f32()?;
            self.u32()?;
        }
        Ok(p)
    }
    fn parameters(&mut self, n: u8) -> Result<Vec<VariableParameter>, DecodeError> {
        // Each is 16 octets: check the whole tail first, so a count of 255 over a short buffer costs nothing.
        if self.left() < 16 * usize::from(n) {
            return Err(DecodeError::Truncated { need: 16 * usize::from(n), at: self.o, have: self.left() });
        }
        (0..n).map(|_| self.parameter()).collect()
    }
}

/// The header alone.
pub fn decode_header(bytes: &[u8]) -> Result<Header, DecodeError> {
    Reader { b: bytes, o: 0 }.header()
}

/// One PDU. A type this codec does not read comes back as [`Pdu::Other`].
pub fn decode(bytes: &[u8]) -> Result<Pdu, DecodeError> {
    let mut r = Reader { b: bytes, o: 0 };
    let header = r.header()?;
    if !(5..=7).contains(&header.version) {
        return Err(DecodeError::Version(header.version));
    }
    Ok(match header.pdu_type {
        pdu_type::ENTITY_STATE => {
            let id = r.id()?;
            let force = r.u8()?;
            let count = r.u8()?;
            let entity_type = r.entity_type()?;
            let alternative_type = r.entity_type()?;
            let linear_velocity = r.vec3f()?;
            let location = r.vec3d()?;
            let orientation = Euler { psi: r.f32()?, theta: r.f32()?, phi: r.f32()? };
            let appearance = r.u32()?;
            let dead_reckoning = DeadReckoningParameters {
                algorithm: r.u8()?,
                other: r.arr()?,
                linear_acceleration: r.vec3f()?,
                angular_velocity: r.vec3f()?,
            };
            let marking_charset = r.u8()?;
            let raw: [u8; 11] = r.arr()?;
            let end = raw.iter().position(|&c| c == 0).unwrap_or(11);
            let marking = raw[..end].iter().map(|&c| char::from(c)).collect();
            let capabilities = r.u32()?;
            let parameters = r.parameters(count)?;
            Pdu::EntityState(EntityState {
                header,
                id,
                force,
                entity_type,
                alternative_type,
                linear_velocity,
                location,
                orientation,
                appearance,
                dead_reckoning,
                marking_charset,
                marking,
                capabilities,
                parameters,
            })
        }
        pdu_type::FIRE => Pdu::Fire(Fire {
            header,
            firing: r.id()?,
            target: r.id()?,
            munition_id: r.id()?,
            event: r.event()?,
            fire_mission_index: r.u32()?,
            location: r.vec3d()?,
            descriptor: r.descriptor()?,
            velocity: r.vec3f()?,
            range: r.f32()?,
        }),
        pdu_type::DETONATION => {
            let firing = r.id()?;
            let target = r.id()?;
            let munition_id = r.id()?;
            let event = r.event()?;
            let velocity = r.vec3f()?;
            let location = r.vec3d()?;
            let descriptor = r.descriptor()?;
            let location_in_entity = r.vec3f()?;
            let result = r.u8()?;
            let count = r.u8()?;
            r.u16()?;
            let parameters = r.parameters(count)?;
            Pdu::Detonation(Detonation {
                header,
                firing,
                target,
                munition_id,
                event,
                velocity,
                location,
                descriptor,
                location_in_entity,
                result,
                parameters,
            })
        }
        pdu_type::COLLISION => {
            let issuing = r.id()?;
            let colliding = r.id()?;
            let event = r.event()?;
            let collision_type = r.u8()?;
            r.u8()?;
            Pdu::Collision(Collision {
                header,
                issuing,
                colliding,
                event,
                collision_type,
                velocity: r.vec3f()?,
                mass: r.f32()?,
                location: r.vec3f()?,
            })
        }
        pdu_type::REMOVE_ENTITY => {
            Pdu::RemoveEntity(RemoveEntity { header, originating: r.id()?, receiving: r.id()?, request_id: r.u32()? })
        }
        pdu_type::TRANSMITTER => {
            let id = r.id()?;
            let radio = r.u16()?;
            let radio_type = RadioType {
                kind: r.u8()?,
                domain: r.u8()?,
                country: r.u16()?,
                category: r.u8()?,
                nomenclature_version: r.u8()?,
                nomenclature: r.u16()?,
            };
            let transmit_state = r.u8()?;
            let input_source = r.u8()?;
            let variable_count = r.u16()?;
            let antenna_location = r.vec3d()?;
            let relative_antenna_location = r.vec3f()?;
            let antenna_pattern_type = r.u16()?;
            let antenna_pattern_length = r.u16()?;
            let frequency = r.u64()?;
            let bandwidth = r.f32()?;
            let power = r.f32()?;
            let modulation =
                Modulation { spread_spectrum: r.u16()?, major: r.u16()?, detail: r.u16()?, system: r.u16()? };
            let crypto_system = r.u16()?;
            let crypto_key = r.u16()?;
            let modulation_length = r.u8()?;
            r.u16()?;
            r.u8()?;
            let modulation_parameters = r.take(usize::from(modulation_length))?.to_vec();
            let antenna_pattern = r.take(usize::from(antenna_pattern_length))?.to_vec();
            let rest = r.left();
            let variable_parameters = r.take(rest)?.to_vec();
            Pdu::Transmitter(Transmitter {
                header,
                id,
                radio,
                radio_type,
                transmit_state,
                input_source,
                variable_count,
                antenna_location,
                relative_antenna_location,
                antenna_pattern_type,
                frequency,
                bandwidth,
                power,
                modulation,
                crypto_system,
                crypto_key,
                modulation_parameters,
                antenna_pattern,
                variable_parameters,
            })
        }
        pdu_type::SIGNAL => {
            let id = r.id()?;
            let radio = r.u16()?;
            let encoding_scheme = r.u16()?;
            let tdl_type = r.u16()?;
            let sample_rate = r.u32()?;
            let data_length = r.u16()?;
            let samples = r.u16()?;
            // Any padding to the 32-bit boundary is left unread.
            let data = r.take(usize::from(data_length).div_ceil(8))?.to_vec();
            Pdu::Signal(Signal {
                header,
                id,
                radio,
                encoding_scheme,
                tdl_type,
                sample_rate,
                data_length,
                samples,
                data,
            })
        }
        pdu_type::RECEIVER => {
            let id = r.id()?;
            let radio = r.u16()?;
            let receiver_state = r.u16()?;
            r.u16()?;
            Pdu::Receiver(Receiver {
                header,
                id,
                radio,
                receiver_state,
                received_power: r.f32()?,
                transmitter: r.id()?,
                transmitter_radio: r.u16()?,
            })
        }
        _ => Pdu::Other(header),
    })
}

// ---- writing -------------------------------------------------------------------------------------------------

#[derive(Default)]
struct Writer(Vec<u8>);

impl Writer {
    fn u8(&mut self, x: u8) {
        self.0.push(x);
    }
    fn u16(&mut self, x: u16) {
        self.0.extend(x.to_be_bytes());
    }
    fn u32(&mut self, x: u32) {
        self.0.extend(x.to_be_bytes());
    }
    fn u64(&mut self, x: u64) {
        self.0.extend(x.to_be_bytes());
    }
    fn f32(&mut self, x: f32) {
        self.0.extend(x.to_be_bytes());
    }
    fn f64(&mut self, x: f64) {
        self.0.extend(x.to_be_bytes());
    }
    fn vec3f(&mut self, v: Vec3) {
        v.to_array().into_iter().for_each(|x| self.f32(x));
    }
    fn vec3d(&mut self, v: DVec3) {
        v.to_array().into_iter().for_each(|x| self.f64(x));
    }
    fn header(&mut self, h: &Header, pdu_type: u8) {
        let version = if h.version == 0 { 7 } else { h.version };
        self.u8(version);
        self.u8(h.exercise);
        self.u8(pdu_type);
        self.u8(family(pdu_type));
        self.u32(h.timestamp);
        self.u16(0); // the length, patched by `finish`
        if version >= 7 {
            self.u8(h.status);
            self.u8(0);
        } else {
            self.u16(0);
        }
    }
    fn id(&mut self, e: &EntityId) {
        self.u16(e.site);
        self.u16(e.application);
        self.u16(e.entity);
    }
    fn event(&mut self, e: &EventId) {
        self.u16(e.site);
        self.u16(e.application);
        self.u16(e.event);
    }
    fn entity_type(&mut self, t: &EntityType) {
        self.u8(t.kind);
        self.u8(t.domain);
        self.u16(t.country);
        self.u8(t.category);
        self.u8(t.subcategory);
        self.u8(t.specific);
        self.u8(t.extra);
    }
    fn descriptor(&mut self, d: &MunitionDescriptor) {
        self.entity_type(&d.munition);
        self.u16(d.warhead);
        self.u16(d.fuse);
        self.u16(d.quantity);
        self.u16(d.rate);
    }
    fn parameter(&mut self, p: &VariableParameter) {
        self.u8(p.record_type);
        self.u8(p.change_indicator);
        self.u16(p.part_attached_to);
        self.u32(p.parameter_type);
        match (p.record_type, &p.attached) {
            (1, Some(t)) => self.entity_type(t),
            (1, None) => self.u64(0),
            _ => {
                self.f32(p.value);
                self.u32(0);
            }
        }
    }
    fn finish(mut self) -> Vec<u8> {
        let n = u16::try_from(self.0.len()).unwrap_or(u16::MAX);
        self.0[8..10].copy_from_slice(&n.to_be_bytes());
        self.0
    }
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum EncodeError {
    #[error("{0}")]
    TooLong(&'static str),
    #[error("PDU type {0} cannot be encoded")]
    Unsupported(u8),
}

/// The octets of `pdu`. The header's type, family and length are set from the PDU itself.
pub fn encode(pdu: &Pdu) -> Result<Vec<u8>, EncodeError> {
    let mut w = Writer::default();
    match pdu {
        Pdu::EntityState(p) => {
            let n = u8::try_from(p.parameters.len())
                .map_err(|_| EncodeError::TooLong("an Entity State PDU carries at most 255 variable parameters"))?;
            w.header(&p.header, pdu_type::ENTITY_STATE);
            w.id(&p.id);
            w.u8(p.force);
            w.u8(n);
            w.entity_type(&p.entity_type);
            w.entity_type(&p.alternative_type);
            w.vec3f(p.linear_velocity);
            w.vec3d(p.location);
            w.f32(p.orientation.psi);
            w.f32(p.orientation.theta);
            w.f32(p.orientation.phi);
            w.u32(p.appearance);
            let dr = &p.dead_reckoning;
            w.u8(dr.algorithm);
            w.0.extend(dr.other);
            w.vec3f(dr.linear_acceleration);
            w.vec3f(dr.angular_velocity);
            w.u8(p.marking_charset);
            let mut marking = [0u8; 11];
            for (m, c) in marking.iter_mut().zip(p.marking.chars()) {
                *m = if c.is_ascii() { c as u8 } else { b'?' };
            }
            w.0.extend(marking);
            w.u32(p.capabilities);
            p.parameters.iter().for_each(|v| w.parameter(v));
        }
        Pdu::Fire(p) => {
            w.header(&p.header, pdu_type::FIRE);
            w.id(&p.firing);
            w.id(&p.target);
            w.id(&p.munition_id);
            w.event(&p.event);
            w.u32(p.fire_mission_index);
            w.vec3d(p.location);
            w.descriptor(&p.descriptor);
            w.vec3f(p.velocity);
            w.f32(p.range);
        }
        Pdu::Detonation(p) => {
            let n = u8::try_from(p.parameters.len())
                .map_err(|_| EncodeError::TooLong("a Detonation PDU carries at most 255 variable parameters"))?;
            w.header(&p.header, pdu_type::DETONATION);
            w.id(&p.firing);
            w.id(&p.target);
            w.id(&p.munition_id);
            w.event(&p.event);
            w.vec3f(p.velocity);
            w.vec3d(p.location);
            w.descriptor(&p.descriptor);
            w.vec3f(p.location_in_entity);
            w.u8(p.result);
            w.u8(n);
            w.u16(0);
            p.parameters.iter().for_each(|v| w.parameter(v));
        }
        Pdu::Collision(p) => {
            w.header(&p.header, pdu_type::COLLISION);
            w.id(&p.issuing);
            w.id(&p.colliding);
            w.event(&p.event);
            w.u8(p.collision_type);
            w.u8(0);
            w.vec3f(p.velocity);
            w.f32(p.mass);
            w.vec3f(p.location);
        }
        Pdu::RemoveEntity(p) => {
            w.header(&p.header, pdu_type::REMOVE_ENTITY);
            w.id(&p.originating);
            w.id(&p.receiving);
            w.u32(p.request_id);
        }
        Pdu::Transmitter(p) => {
            let modulation = u8::try_from(p.modulation_parameters.len())
                .map_err(|_| EncodeError::TooLong("modulation parameters are at most 255 octets"))?;
            let pattern = u16::try_from(p.antenna_pattern.len())
                .map_err(|_| EncodeError::TooLong("an antenna pattern is at most 65535 octets"))?;
            w.header(&p.header, pdu_type::TRANSMITTER);
            w.id(&p.id);
            w.u16(p.radio);
            let t = &p.radio_type;
            w.u8(t.kind);
            w.u8(t.domain);
            w.u16(t.country);
            w.u8(t.category);
            w.u8(t.nomenclature_version);
            w.u16(t.nomenclature);
            w.u8(p.transmit_state);
            w.u8(p.input_source);
            w.u16(if p.header.version == 0 || p.header.version >= 7 { p.variable_count } else { 0 });
            w.vec3d(p.antenna_location);
            w.vec3f(p.relative_antenna_location);
            w.u16(p.antenna_pattern_type);
            w.u16(pattern);
            w.u64(p.frequency);
            w.f32(p.bandwidth);
            w.f32(p.power);
            let m = &p.modulation;
            w.u16(m.spread_spectrum);
            w.u16(m.major);
            w.u16(m.detail);
            w.u16(m.system);
            w.u16(p.crypto_system);
            w.u16(p.crypto_key);
            w.u8(modulation);
            w.u16(0);
            w.u8(0);
            w.0.extend(&p.modulation_parameters);
            w.0.extend(&p.antenna_pattern);
            w.0.extend(&p.variable_parameters);
        }
        Pdu::Signal(p) => {
            let bits = if p.data_length == 0 { p.data.len() * 8 } else { usize::from(p.data_length) };
            let bits =
                u16::try_from(bits).map_err(|_| EncodeError::TooLong("Signal data is a 16-bit count of bits"))?;
            w.header(&p.header, pdu_type::SIGNAL);
            w.id(&p.id);
            w.u16(p.radio);
            w.u16(p.encoding_scheme);
            w.u16(p.tdl_type);
            w.u32(p.sample_rate);
            w.u16(bits);
            w.u16(p.samples);
            w.0.extend(&p.data);
            w.0.resize(w.0.len().next_multiple_of(4), 0);
        }
        Pdu::Receiver(p) => {
            w.header(&p.header, pdu_type::RECEIVER);
            w.id(&p.id);
            w.u16(p.radio);
            w.u16(p.receiver_state);
            w.u16(0);
            w.f32(p.received_power);
            w.id(&p.transmitter);
            w.u16(p.transmitter_radio);
        }
        Pdu::Other(h) => return Err(EncodeError::Unsupported(h.pdu_type)),
    }
    if w.0.len() > usize::from(u16::MAX) {
        return Err(EncodeError::TooLong("a PDU is at most 65535 octets"));
    }
    Ok(w.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn espdu() -> EntityState {
        EntityState {
            header: Header::new(pdu_type::ENTITY_STATE, 1, seconds_to_timestamp(12.5, true)),
            id: EntityId { site: 1, application: 2, entity: 3 },
            force: 1,
            entity_type: EntityType {
                kind: 1,
                domain: 2,
                country: 225,
                category: 1,
                subcategory: 2,
                specific: 3,
                extra: 0,
            },
            linear_velocity: Vec3::new(10.0, -2.0, 0.5),
            location: DVec3::new(-2_707_000.25, -4_353_000.5, 3_781_000.75),
            orientation: Euler { psi: 0.5, theta: -0.1, phi: 0.05 },
            dead_reckoning: DeadReckoningParameters {
                algorithm: 4,
                linear_acceleration: Vec3::Y,
                ..Default::default()
            },
            marking_charset: 1,
            marking: "HAWK 04".into(),
            parameters: vec![
                VariableParameter { parameter_type: 4096 + 11, value: 0.75, ..Default::default() },
                VariableParameter {
                    record_type: 1,
                    parameter_type: 1,
                    attached: Some(EntityType { kind: 2, ..Default::default() }),
                    ..Default::default()
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn every_type_round_trips_at_its_standard_length() {
        let es = espdu();
        let id = es.id;
        let pdus = [
            (Pdu::EntityState(es), ESPDU_FIXED_LENGTH + 32),
            (
                Pdu::Fire(Fire {
                    header: Header::new(2, 1, 0),
                    firing: id,
                    range: 4000.0,
                    location: DVec3::splat(1e6),
                    ..Default::default()
                }),
                FIRE_LENGTH,
            ),
            (
                Pdu::Detonation(Detonation {
                    header: Header::new(3, 1, 0),
                    result: 5,
                    parameters: vec![VariableParameter::default()],
                    ..Default::default()
                }),
                DETONATION_FIXED_LENGTH + 16,
            ),
            (
                Pdu::Collision(Collision { header: Header::new(4, 1, 0), mass: 900.0, ..Default::default() }),
                COLLISION_LENGTH,
            ),
            (
                Pdu::RemoveEntity(RemoveEntity {
                    header: Header::new(12, 1, 0),
                    originating: id,
                    receiving: id,
                    request_id: 9,
                }),
                REMOVE_ENTITY_LENGTH,
            ),
            (
                Pdu::Transmitter(Transmitter {
                    header: Header::new(25, 1, 0),
                    frequency: 9_400_000_000, // above i32::MAX: the PDU keeps all 64 bits
                    modulation_parameters: vec![1, 2, 3],
                    antenna_pattern: vec![9; 5],
                    ..Default::default()
                }),
                TRANSMITTER_FIXED_LENGTH + 8,
            ),
            (
                Pdu::Signal(Signal {
                    header: Header::new(26, 1, 0),
                    encoding_scheme: 1,
                    data: vec![7; 5],
                    data_length: 40,
                    ..Default::default()
                }),
                SIGNAL_FIXED_LENGTH + 8,
            ),
            (
                Pdu::Receiver(Receiver {
                    header: Header::new(27, 1, 0),
                    receiver_state: 2,
                    received_power: -40.5,
                    ..Default::default()
                }),
                RECEIVER_LENGTH,
            ),
        ];
        for (pdu, len) in pdus {
            let bytes = encode(&pdu).unwrap();
            assert_eq!(bytes.len(), len, "{:?}", pdu.header().pdu_type);
            assert_eq!(decode_header(&bytes).unwrap().length as usize, len);
            let back = decode(&bytes).unwrap();
            assert_eq!(encode(&back).unwrap(), bytes, "re-encoding is octet-identical");
            for cut in 0..bytes.len() {
                // Signal data and the Transmitter tail are counted, so any cut fails cleanly or decodes less.
                let _ = decode(&bytes[..cut]);
            }
        }
    }

    #[test]
    fn fields_survive_and_marks_are_ascii() {
        let es = espdu();
        let Pdu::EntityState(back) = decode(&encode(&Pdu::EntityState(es.clone())).unwrap()).unwrap() else { panic!() };
        assert_eq!(back.header.length as usize, ESPDU_FIXED_LENGTH + 32);
        let es = EntityState { header: back.header, ..es };
        assert_eq!(back, es);
        assert!(decode(&[7, 1, 1, 1]).is_err());
        assert_eq!(decode(&[4, 1, 1, 1, 0, 0, 0, 0, 0, 12, 0, 0]), Err(DecodeError::Version(4)));
        assert!(matches!(decode(&[7, 1, 99, 1, 0, 0, 0, 0, 0, 12, 0, 0]), Ok(Pdu::Other(h)) if h.pdu_type == 99));
    }

    #[test]
    fn timestamps_count_from_the_hour() {
        let t = seconds_to_timestamp(1800.25, true);
        let (s, abs) = timestamp_to_seconds(t);
        assert!(abs && (s - 1800.25).abs() < 2.0 * TIMESTAMP_UNIT);
        // 3599.9 s past 10:00 read just after 11:00 belongs to 10:59:59.9.
        let now = 11.0 * 3600.0 + 1.0;
        let raw = seconds_to_timestamp(3599.9, true);
        assert!((timestamp_to_unix(raw, now) - (11.0 * 3600.0 - 0.1)).abs() < 1e-5);
    }
}
