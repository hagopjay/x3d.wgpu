//! The DIS runtime inside a [`Scene`]: the host API, the per-frame step, and making a DISEntityManager's
//! entities (a transform node and the mapping's model spliced under it, behind a switch of its own).

use super::runtime::{Espdu, Mode, Out, Spawn};
use crate::runtime::{Changes, LOAD_TIME, Local, Pool, TransformNode, Trs, Value};
use crate::scene::{Scene, SwitchGuard};

impl Scene {
    /// Hand the scene one datagram that arrived on (address, port) — or on no channel in particular, which
    /// every DIS node takes. It is read on the next [`Scene::advance`].
    pub fn dis_receive(&mut self, bytes: &[u8], channel: Option<(&str, u16)>) {
        self.dis.receive(bytes, channel);
    }

    /// The datagrams the scene's writers produced since the last call: (octets, address, port).
    pub fn dis_take_outgoing(&mut self) -> Vec<super::runtime::Packet> {
        std::mem::take(&mut self.dis.outbox)
    }

    /// Every (address, port) the scene's DIS nodes read or write.
    pub fn dis_channels(&self) -> Vec<(String, u16)> {
        self.dis.channels()
    }

    /// Tie PDU time to the wall clock: `unix_now` (seconds since 1970) is the moment of scene time `t`.
    /// Without it PDU time is scene time, which is what tests and `render --time` want.
    pub fn dis_set_clock(&mut self, unix_now: f64, t: f64) {
        self.dis.clock_offset = unix_now - (LOAD_TIME + t.max(0.0));
    }

    /// The (address, port) pairs a host must listen on.
    pub fn dis_listen_channels(&self) -> Vec<(String, u16)> {
        self.dis.listen_channels()
    }

    /// What the DISEntityManagers are drawing now: (entity number, position, seconds since its last PDU as of
    /// the last [`Scene::advance`]'s clock).
    pub fn dis_shown(&self) -> Vec<(u16, glam::Vec3, f64)> {
        let espdus = self.dis.espdus.iter().filter(|e| e.spawned.is_some() && !e.retired && e.net.active);
        espdus.map(|e| (e.pdu.id.entity, e.translation, self.dis.now - e.net.last_heard)).collect()
    }

    pub fn has_dis(&self) -> bool {
        !self.dis.is_empty()
    }

    /// One frame of DIS at scene time `now` (absolute): returns what moved and the events to send.
    pub(crate) fn step_dis(&mut self, now: f64) -> (Changes, Vec<(u32, &'static str, Out)>) {
        let mut changes = Changes::default();
        let t = now + self.dis.clock_offset;
        self.dis.now = t;
        for s in self.dis.read_inbox(t) {
            changes.merge(self.spawn_entity(s));
        }
        let (poses, gone) = self.dis.tick(t);
        for (i, translation, rotation) in poses {
            for &n in &self.dis.espdus[i as usize].nodes {
                if let Local::Trs(trs) = &mut self.nodes[n as usize].local {
                    trs.translation = translation;
                    trs.rotation = rotation;
                    changes.transforms = true;
                }
            }
        }
        for i in gone {
            let e = &mut self.dis.espdus[i as usize];
            if let Some((m, switch)) = e.spawned {
                e.retired = true;
                self.switches[switch as usize] = -1;
                changes.switches = true;
                let id = e.pdu.id;
                let m = &mut self.dis.managers[m as usize];
                m.entities.remove(&id);
                m.removed += 1;
                self.dis.stats.removed += 1;
            }
        }
        let mut events = self.dis.take_events();
        for m in &mut self.dis.managers {
            if let Some(a) = m.anim {
                // MFNode events carry no nodes here: a ROUTE learns that entities came or went, once a frame.
                if std::mem::take(&mut m.added) > 0 {
                    events.push((a, "addedEntities", Out::V(Value::Bool(true))));
                }
                if std::mem::take(&mut m.removed) > 0 {
                    events.push((a, "removedEntities", Out::V(Value::Bool(true))));
                }
            } else {
                (m.added, m.removed) = (0, 0);
            }
        }
        if changes.transforms {
            self.update_worlds();
            self.update_light_worlds();
        }
        (changes, events)
    }

    /// A manager meets a new entity: its own EspduTransform reader, under the manager's parent, drawing the
    /// best mapping's model. An entity that went quiet and comes back reuses its node and model.
    fn spawn_entity(&mut self, s: Spawn) -> Changes {
        let mut changes = Changes::default();
        let id = s.pdu.id;
        // Back after a timeout: the same EspduTransform, shown again.
        let again =
            self.dis.espdus.iter().position(|e| e.spawned.is_some_and(|(m, _)| m == s.manager) && e.pdu.id == id);
        let index = match again {
            Some(i) => {
                let (_, switch) = self.dis.espdus[i].spawned.expect("found by it");
                self.dis.espdus[i].retired = false;
                self.switches[switch as usize] = 0;
                changes.switches = true;
                i
            }
            None => {
                let m = &self.dis.managers[s.manager as usize];
                let parent = m.parent;
                let model = m.pick(&s.pdu.entity_type).and_then(|m| m.model.clone());
                let node = self.nodes.len() as u32;
                let world = self.nodes[parent as usize].world;
                self.nodes.push(TransformNode { parent: Some(parent), local: Local::Trs(Trs::default()), world });
                let switch = self.switches.len() as u32;
                self.switches.push(0);
                if let Some(model) = model {
                    let first = self.draws.len();
                    let name = format!("DIS {}:{}:{}", id.site, id.application, id.entity);
                    self.splice(&model, world, node, (&[], &[], None, 0), &[], &name);
                    let guard = SwitchGuard { switch, child: 0 };
                    for d in &mut self.draws[first..] {
                        d.switches = d.switches.iter().copied().chain([guard]).collect();
                    }
                    changes.scene = true;
                    changes.lights = true;
                }
                let mut e = Espdu::default();
                e.nodes = vec![node];
                e.spawned = Some((s.manager, switch));
                e.pdu.id = id;
                e.net.mode = Mode::Reader;
                e.net.announce = false;
                if let Some((a, p)) = &s.channel {
                    (e.net.address, e.net.port) = (a.clone(), *p);
                } else {
                    let m = &self.dis.managers[s.manager as usize];
                    (e.net.address, e.net.port) = (m.address.clone(), m.port);
                }
                self.dis.espdus.push(e);
                self.dis.espdus.len() - 1
            }
        };
        let e = &mut self.dis.espdus[index];
        e.net.last_heard = s.arrival;
        e.net.received += 1;
        e.net.last_applied = f64::NEG_INFINITY;
        e.set_pending(s.pdu, s.arrival);
        let m = &mut self.dis.managers[s.manager as usize];
        m.entities.insert(id, index as u32);
        m.added += 1;
        self.dis.stats.added += 1;
        changes.transforms = true;
        changes
    }
}

/// An owned event value as a [`Value`] in `pool`.
pub(crate) fn to_value(out: Out, pool: &mut Pool) -> Value {
    match out {
        Out::V(v) => v,
        Out::S(s) => pool.string(&s),
        Out::L(l) => pool.list(l),
    }
}
