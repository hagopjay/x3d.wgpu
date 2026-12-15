//! S8 networking, first slice (a project extension; no transport, no DIS): replicas of one scene that
//! exchange edits as CRDT operations, and sessions that can be recorded and replayed.
//!
//! - **Shared fields.** A scene names what it shares: `<MetadataString name='sync' value='"Crate" "Paint"'/>`
//!   (the parser makes those DEFs editable, like ROUTE targets).
//! - **Ops.** A local edit is applied with [`Scene::inject`] (the SAI path: the ROUTE cascade runs) and
//!   becomes an [`Op`]: sender, per-sender sequence number, Lamport time, `DEF.field`, value, scene time.
//! - **CRDT.** Each shared field is a last-writer-wins register ordered by (Lamport, sender). A replica
//!   applies a remote op only if it beats the field's current winner, so replicas that saw the same ops,
//!   in any order, end in the same state (for fields whose effect depends on the latest value only;
//!   a BooleanToggle-style history field would need an op-based counter instead: not here).
//! - **Delivery.** Ops from one sender are applied in sequence order; later ones wait in a buffer. An op
//!   still missing after [`Replica::GAP_TICKS`] ticks is reported in [`Replica::gaps`]: a dropped op is
//!   detected, not silently absorbed.
//! - **Record and replay.** A [`Session`] is the schedule of local edits and deliveries per tick. Replaying it
//!   into fresh replicas must give the same per-tick state digests ([`Replica::trace`]).
//!
//! The network here is simulated in-process (seeded delays and reordering). WebTransport datagrams and
//! quantisation, the rest of the roadmap's S8, are not built.

use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};

use crate::Scene;
use crate::runtime::{Local, Value};

/// One replicated edit.
#[derive(Debug, Clone, PartialEq)]
pub struct Op {
    pub sender: u32,
    pub seq: u64,
    pub lamport: u64,
    pub def: String,
    pub field: String,
    pub value: Value,
    /// Scene time it was issued at (seconds).
    pub at: f64,
}

/// The CRDT state of one replica, apart from its scene: the Lamport clock, this replica's op counter, each
/// shared field's winning stamp, and the per-sender delivery queue. A host that already owns a [`Scene`] (the
/// web viewer) keeps a `Book` beside it; [`Replica`] pairs one with a scene of its own.
#[derive(Debug, Clone)]
pub struct Book {
    pub id: u32,
    lamport: u64,
    seq: u64,
    winners: HashMap<(String, String), (u64, u32)>,
    /// The winning value of each shared field, for [`Book::state_digest`].
    values: BTreeMap<(String, String), Value>,
    next: BTreeMap<u32, u64>,
    pending: BTreeMap<u32, BTreeMap<u64, (Op, u64)>>,
    tick: u64,
    /// When off, remote ops are applied in arrival order, ignoring the LWW order (the control).
    pub lww: bool,
    /// (sender, seq) of ops detected as missing.
    pub gaps: Vec<(u32, u64)>,
    /// Ops applied (local and remote) and remote ops that lost to a newer write.
    pub applied: u64,
    pub overruled: u64,
    /// Remote ops refused because their DEF is not one the scene shares.
    pub refused: u64,
}

impl Book {
    /// Ticks an op may be overtaken before the one it waits for counts as lost.
    pub const GAP_TICKS: u64 = 30;

    pub fn new(id: u32) -> Self {
        Self {
            id,
            lamport: 0,
            seq: 0,
            winners: HashMap::new(),
            values: BTreeMap::new(),
            next: BTreeMap::new(),
            pending: BTreeMap::new(),
            tick: 0,
            lww: true,
            gaps: Vec::new(),
            applied: 0,
            overruled: 0,
            refused: 0,
        }
    }

    /// Whether `scene` shares `def` (its `<MetadataString name='sync'>` lists it). Only shared DEFs are edited
    /// over the network: a peer cannot reach any other node or field.
    pub fn shares(scene: &Scene, def: &str) -> bool {
        scene.shared.iter().any(|d| d == def)
    }

    /// A local edit at scene time `t`: applied to `scene`, returned for the others.
    pub fn edit(&mut self, scene: &mut Scene, def: &str, field: &str, value: Value, t: f64) -> Op {
        self.lamport += 1;
        self.seq += 1;
        let op = Op {
            sender: self.id,
            seq: self.seq,
            lamport: self.lamport,
            def: def.into(),
            field: field.into(),
            value,
            at: t,
        };
        self.winners.insert((op.def.clone(), op.field.clone()), (op.lamport, op.sender));
        self.values.insert((op.def.clone(), op.field.clone()), value);
        self.applied += 1;
        scene.inject(def, field, value, t);
        op
    }

    /// An op from another replica arrives. One of this replica's own ops coming back (a relay echoes
    /// to everyone) is a duplicate and is ignored.
    pub fn receive(&mut self, scene: &mut Scene, op: Op) {
        if op.sender == self.id {
            return;
        }
        let next = *self.next.entry(op.sender).or_insert(1);
        if op.seq < next {
            return; // a duplicate
        }
        self.pending.entry(op.sender).or_default().insert(op.seq, (op, self.tick));
        self.drain(scene);
    }

    fn drain(&mut self, scene: &mut Scene) {
        let senders: Vec<u32> = self.pending.keys().copied().collect();
        for s in senders {
            loop {
                let next = *self.next.entry(s).or_insert(1);
                let Some((op, _)) = self.pending.get_mut(&s).and_then(|p| p.remove(&next)) else { break };
                self.next.insert(s, next + 1);
                self.apply(scene, &op);
            }
        }
    }

    fn apply(&mut self, scene: &mut Scene, op: &Op) {
        self.lamport = self.lamport.max(op.lamport) + 1;
        if !Self::shares(scene, &op.def) {
            self.refused += 1;
            return; // not a shared DEF: a peer does not get to edit it
        }
        let key = (op.def.clone(), op.field.clone());
        let stamp = (op.lamport, op.sender);
        if self.lww && self.winners.get(&key).is_some_and(|w| *w > stamp) {
            self.overruled += 1;
            return; // an older write: the register keeps the newer one
        }
        self.values.insert(key.clone(), op.value);
        self.winners.insert(key, stamp);
        self.applied += 1;
        scene.inject(&op.def, &op.field, op.value, op.at);
    }

    /// Count a tick and report ops still missing after [`Book::GAP_TICKS`].
    pub fn check(&mut self) {
        self.tick += 1;
        for (s, p) in &self.pending {
            let want = self.next.get(s).copied().unwrap_or(1);
            if let Some((_, since)) = p.values().next()
                && self.tick - since > Self::GAP_TICKS
                && !self.gaps.contains(&(*s, want))
            {
                self.gaps.push((*s, want));
            }
        }
    }

    /// A hash of the shared state alone: every shared field's winning value and stamp. Replicas that have
    /// seen the same ops have the same state digest, whatever their clocks have animated meanwhile (the
    /// scene [`digest`] also covers animated nodes, so it only matches between replicas stepped in lockstep).
    pub fn state_digest(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for (k, v) in &self.values {
            k.hash(&mut h);
            self.winners.get(k).hash(&mut h);
            format!("{v:?}").hash(&mut h);
        }
        h.finish()
    }

    /// Ops waiting for an earlier op of the same sender.
    pub fn waiting(&self) -> usize {
        self.pending.values().map(BTreeMap::len).sum()
    }
}

/// A replica of the scene: a [`Book`] and a scene of its own. Derefs to its book.
#[derive(Debug)]
pub struct Replica {
    pub scene: Scene,
    book: Book,
    /// One state digest per tick.
    pub trace: Vec<u64>,
}

impl std::ops::Deref for Replica {
    type Target = Book;
    fn deref(&self) -> &Book {
        &self.book
    }
}
impl std::ops::DerefMut for Replica {
    fn deref_mut(&mut self) -> &mut Book {
        &mut self.book
    }
}

impl Replica {
    /// Ticks an op may be overtaken before the one it waits for counts as lost.
    pub const GAP_TICKS: u64 = Book::GAP_TICKS;

    pub fn new(id: u32, scene: Scene) -> Self {
        Self { scene, book: Book::new(id), trace: Vec::new() }
    }

    /// A local edit at scene time `t`: applied here, returned for the others.
    pub fn edit(&mut self, def: &str, field: &str, value: Value, t: f64) -> Op {
        self.book.edit(&mut self.scene, def, field, value, t)
    }

    /// An op from another replica arrives.
    pub fn receive(&mut self, op: Op) {
        self.book.receive(&mut self.scene, op);
    }

    /// Advance to scene time `t`, check for lost ops, and record the state digest.
    pub fn step(&mut self, t: f64) -> u64 {
        self.book.check();
        self.scene.advance(t);
        let d = digest(&self.scene);
        self.trace.push(d);
        d
    }
}

// ---- wire format -------------------------------------------------------------------------------------------
//
// One op as octets, for a relay (`x3dgo relay`, room mode=ops) or any other transport. Big-endian:
//
//   "X3OP" | u8 version (1) | u32 sender | u64 seq | u64 lamport | f64 at
//   | u16 len + DEF (UTF-8) | u16 len + field (UTF-8) | u8 value tag | value
//
// Tags: 1 Bool (u8), 2 Int (i32), 3 Float (f32), 4 Time (f64), 5 Vec2 (2 f32), 6 Vec3 (3 f32),
// 7 Vec3d (3 f64), 8 Vec4 (4 f32), 9 Rotation (quaternion x y z w, 4 f32). SFString and MF values live in
// the scene's pools, not in the value, so they are not sent: [`Op::encode`] returns `None` for them.

const OP_MAGIC: &[u8; 4] = b"X3OP";

impl Op {
    /// The op as octets, or `None` for a value kind the wire does not carry (strings, lists).
    pub fn encode(&self) -> Option<Vec<u8>> {
        let mut b = Vec::with_capacity(64 + self.def.len() + self.field.len());
        b.extend_from_slice(OP_MAGIC);
        b.push(1);
        b.extend_from_slice(&self.sender.to_be_bytes());
        b.extend_from_slice(&self.seq.to_be_bytes());
        b.extend_from_slice(&self.lamport.to_be_bytes());
        b.extend_from_slice(&self.at.to_be_bytes());
        for s in [&self.def, &self.field] {
            let n = u16::try_from(s.len()).ok()?;
            b.extend_from_slice(&n.to_be_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        let f = |b: &mut Vec<u8>, v: &[f32]| v.iter().for_each(|x| b.extend_from_slice(&x.to_be_bytes()));
        match self.value {
            Value::Bool(v) => b.extend_from_slice(&[1, u8::from(v)]),
            Value::Int(v) => {
                b.push(2);
                b.extend_from_slice(&v.to_be_bytes());
            }
            Value::Float(v) => {
                b.push(3);
                f(&mut b, &[v]);
            }
            Value::Time(v) => {
                b.push(4);
                b.extend_from_slice(&v.to_be_bytes());
            }
            Value::Vec2(v) => {
                b.push(5);
                f(&mut b, &v.to_array());
            }
            Value::Vec3(v) => {
                b.push(6);
                f(&mut b, &v.to_array());
            }
            Value::Vec3d(v) => {
                b.push(7);
                v.to_array().iter().for_each(|x| b.extend_from_slice(&x.to_be_bytes()));
            }
            Value::Vec4(v) => {
                b.push(8);
                f(&mut b, &v.to_array());
            }
            Value::Rotation(q) => {
                b.push(9);
                f(&mut b, &q.to_array());
            }
            Value::Str(_) | Value::List(_) => return None,
        }
        Some(b)
    }

    /// Read an op written by [`Op::encode`]. Every read is checked: short or hostile input is an `Err`.
    pub fn decode(b: &[u8]) -> Result<Op, String> {
        struct R<'a>(&'a [u8], usize);
        impl R<'_> {
            fn take(&mut self, n: usize) -> Result<&[u8], String> {
                let s = self.0.get(self.1..self.1 + n).ok_or_else(|| format!("op truncated at octet {}", self.1))?;
                self.1 += n;
                Ok(s)
            }
            fn arr<const N: usize>(&mut self) -> Result<[u8; N], String> {
                Ok(self.take(N)?.try_into().expect("take gave N octets"))
            }
            fn f32s<const N: usize>(&mut self) -> Result<[f32; N], String> {
                let mut v = [0.0; N];
                for x in &mut v {
                    *x = f32::from_be_bytes(self.arr()?);
                }
                Ok(v)
            }
            fn text(&mut self) -> Result<String, String> {
                let n = usize::from(u16::from_be_bytes(self.arr()?));
                String::from_utf8(self.take(n)?.to_vec()).map_err(|_| "op name is not UTF-8".to_string())
            }
        }
        let mut r = R(b, 0);
        if r.take(4)? != OP_MAGIC {
            return Err("not an X3OP op".into());
        }
        if r.arr::<1>()?[0] != 1 {
            return Err("unknown op version".into());
        }
        let sender = u32::from_be_bytes(r.arr()?);
        let seq = u64::from_be_bytes(r.arr()?);
        let lamport = u64::from_be_bytes(r.arr()?);
        let at = f64::from_be_bytes(r.arr()?);
        let def = r.text()?;
        let field = r.text()?;
        let value = match r.arr::<1>()?[0] {
            1 => Value::Bool(r.arr::<1>()?[0] != 0),
            2 => Value::Int(i32::from_be_bytes(r.arr()?)),
            3 => Value::Float(r.f32s::<1>()?[0]),
            4 => Value::Time(f64::from_be_bytes(r.arr()?)),
            5 => Value::Vec2(glam::Vec2::from_array(r.f32s()?)),
            6 => Value::Vec3(glam::Vec3::from_array(r.f32s()?)),
            7 => Value::Vec3d(glam::DVec3::new(
                f64::from_be_bytes(r.arr()?),
                f64::from_be_bytes(r.arr()?),
                f64::from_be_bytes(r.arr()?),
            )),
            8 => Value::Vec4(glam::Vec4::from_array(r.f32s()?)),
            9 => Value::Rotation(glam::Quat::from_array(r.f32s()?)),
            t => return Err(format!("unknown value tag {t}")),
        };
        if r.1 != b.len() {
            return Err(format!("{} octets after the op", b.len() - r.1));
        }
        Ok(Op { sender, seq, lamport, def, field, value, at })
    }
}

/// A hash of what a viewer could see change: every Transform's fields, every material, every Switch.
pub fn digest(scene: &Scene) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let f = |h: &mut std::collections::hash_map::DefaultHasher, v: &[f32]| v.iter().for_each(|x| x.to_bits().hash(h));
    for n in &scene.nodes {
        if let Local::Trs(t) = n.local {
            f(&mut h, &t.translation.to_array());
            f(&mut h, &t.rotation.to_array());
            f(&mut h, &t.scale.to_array());
        }
    }
    for m in &scene.materials {
        f(&mut h, &m.diffuse.to_array());
        f(&mut h, &m.emissive.to_array());
        f(&mut h, &[m.transparency]);
    }
    scene.switches.hash(&mut h);
    h.finish()
}

/// What happens at one tick of a recorded session.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// Replica `replica` edits `def.field` (its op number is the replica's next).
    Edit { replica: u32, def: String, field: String, value: Value },
    /// Op `seq` of `sender` reaches replica `to`.
    Deliver { to: u32, sender: u32, seq: u64 },
}

/// A recorded session: events per tick, and the clock.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Session {
    pub dt: f64,
    pub ticks: Vec<Vec<Event>>,
}

impl Session {
    /// Play the session into fresh replicas of `scene` (one per id `0..n`); returns them.
    /// `lww` off turns the CRDT order off (the divergence control).
    pub fn play(&self, scene: &Scene, n: u32, lww: bool) -> Vec<Replica> {
        let mut reps: Vec<Replica> = (0..n)
            .map(|i| {
                let mut r = Replica::new(i, scene.clone());
                r.lww = lww;
                r
            })
            .collect();
        let mut sent: HashMap<(u32, u64), Op> = HashMap::new();
        for (k, events) in self.ticks.iter().enumerate() {
            let t = k as f64 * self.dt;
            for e in events {
                match e {
                    Event::Edit { replica, def, field, value } => {
                        let op = reps[*replica as usize].edit(def, field, *value, t);
                        sent.insert((op.sender, op.seq), op);
                    }
                    Event::Deliver { to, sender, seq } => {
                        if let Some(op) = sent.get(&(*sender, *seq)) {
                            reps[*to as usize].receive(op.clone());
                        }
                    }
                }
            }
            for r in &mut reps {
                r.step(t);
            }
        }
        reps
    }
}
