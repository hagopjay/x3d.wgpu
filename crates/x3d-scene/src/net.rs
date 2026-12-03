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

/// A replica of the scene.
#[derive(Debug)]
pub struct Replica {
    pub id: u32,
    pub scene: Scene,
    lamport: u64,
    seq: u64,
    winners: HashMap<(String, String), (u64, u32)>,
    next: BTreeMap<u32, u64>,
    pending: BTreeMap<u32, BTreeMap<u64, (Op, u64)>>,
    tick: u64,
    /// When off, remote ops are applied in arrival order, ignoring the LWW order (the control).
    pub lww: bool,
    /// (sender, seq) of ops detected as missing.
    pub gaps: Vec<(u32, u64)>,
    /// One state digest per tick.
    pub trace: Vec<u64>,
}

impl Replica {
    /// Ticks an op may be overtaken before the one it waits for counts as lost.
    pub const GAP_TICKS: u64 = 30;

    pub fn new(id: u32, scene: Scene) -> Self {
        Self {
            id,
            scene,
            lamport: 0,
            seq: 0,
            winners: HashMap::new(),
            next: BTreeMap::new(),
            pending: BTreeMap::new(),
            tick: 0,
            lww: true,
            gaps: Vec::new(),
            trace: Vec::new(),
        }
    }

    /// A local edit at scene time `t`: applied here, returned for the others.
    pub fn edit(&mut self, def: &str, field: &str, value: Value, t: f64) -> Op {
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
        self.scene.inject(def, field, value, t);
        op
    }

    /// An op from another replica arrives.
    pub fn receive(&mut self, op: Op) {
        let next = *self.next.entry(op.sender).or_insert(1);
        if op.seq < next {
            return; // a duplicate
        }
        self.pending.entry(op.sender).or_default().insert(op.seq, (op, self.tick));
        self.drain();
    }

    fn drain(&mut self) {
        let senders: Vec<u32> = self.pending.keys().copied().collect();
        for s in senders {
            loop {
                let next = *self.next.entry(s).or_insert(1);
                let Some((op, _)) = self.pending.get_mut(&s).and_then(|p| p.remove(&next)) else { break };
                self.next.insert(s, next + 1);
                self.apply(&op);
            }
        }
    }

    fn apply(&mut self, op: &Op) {
        self.lamport = self.lamport.max(op.lamport) + 1;
        let key = (op.def.clone(), op.field.clone());
        let stamp = (op.lamport, op.sender);
        if self.lww && self.winners.get(&key).is_some_and(|w| *w > stamp) {
            return; // an older write: the register keeps the newer one
        }
        self.winners.insert(key, stamp);
        self.scene.inject(&op.def, &op.field, op.value, op.at);
    }

    /// Advance to scene time `t`, check for lost ops, and record the state digest.
    pub fn step(&mut self, t: f64) -> u64 {
        self.tick += 1;
        self.scene.advance(t);
        for (s, p) in &self.pending {
            let want = self.next.get(s).copied().unwrap_or(1);
            if let Some((_, since)) = p.values().next()
                && self.tick - since > Self::GAP_TICKS
                && !self.gaps.contains(&(*s, want))
            {
                self.gaps.push((*s, want));
            }
        }
        let d = digest(&self.scene);
        self.trace.push(d);
        d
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
        let mut reps: Vec<Replica> = (0..n).map(|i| Replica { lww, ..Replica::new(i, scene.clone()) }).collect();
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
