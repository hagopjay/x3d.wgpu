//! Loading the DIS nodes (see [`crate::dis`] for what they do at run time).

use glam::{DVec3, Mat4, Quat, Vec3};
use roxmltree::{Document, Node};

use super::{Loader, NodeExt, Result, elements};
use crate::dis::runtime::{Espdu, Frame, Manager, Mapping, Radio, RadioKind};
use crate::runtime::{List, Local, TransformNode, Value};

/// Attributes that are not DIS state (or are read elsewhere).
const SKIP: &[&str] = &[
    "DEF",
    "USE",
    "containerField",
    "class",
    "id",
    "style",
    "description",
    "bboxCenter",
    "bboxSize",
    "bboxDisplay",
    "visible",
    "scale",
    "center",
    "scaleOrientation",
    "geoSystem",
    "rtpHeaderExpected",
    "multicastRelayHost",
    "multicastRelayPort",
    "whichGeometry",
    // Events, not state: firing at load would send a Fire PDU nobody asked for.
    "fired1",
    "fired2",
];

/// Each DIS state attribute of `n` as an event value: `set(name, value, text, list)`.
fn each_field<'a, 'i>(n: Node<'a, 'i>, mut set: impl FnMut(&str, Value, Option<&str>, Option<&List>)) {
    for a in n.attributes() {
        let name = a.name();
        if SKIP.contains(&name) {
            continue;
        }
        let text = a.value();
        let value: Option<(Value, Option<List>)> = match name {
            "address" | "marking" | "networkMode" => {
                set(name, Value::Bool(false), Some(text), None);
                continue;
            }
            "enabled" => n.field::<bool>(name).ok().flatten().map(|b| (Value::Bool(b), None)),
            "readInterval" | "writeInterval" => n.field::<f64>(name).ok().flatten().map(|t| (Value::Time(t), None)),
            "rotation" => n.field::<Quat>(name).ok().flatten().map(|q| (Value::Rotation(q), None)),
            "geoCoords" => n.field::<DVec3>(name).ok().flatten().map(|v| (Value::Vec3d(v), None)),
            "translation"
            | "linearVelocity"
            | "linearAcceleration"
            | "munitionStartPoint"
            | "munitionEndPoint"
            | "detonationLocation"
            | "detonationRelativeLocation"
            | "antennaLocation"
            | "relativeAntennaLocation" => n.field::<Vec3>(name).ok().flatten().map(|v| (Value::Vec3(v), None)),
            "firingRange" | "power" | "transmitFrequencyBandwidth" | "receivedPower" => {
                n.field::<f32>(name).ok().flatten().map(|x| (Value::Float(x), None))
            }
            "articulationParameterArray" => n
                .field::<Vec<f32>>(name)
                .ok()
                .flatten()
                .map(|v| (Value::Bool(false), Some(List::Float(v.into_iter().take(255).collect())))),
            _ if name.ends_with("Array") || name == "data" => n
                .field::<Vec<i32>>(name)
                .ok()
                .flatten()
                .map(|v| (Value::Bool(false), Some(List::Int(v.into_iter().take(8192).collect())))),
            _ => n.field::<i32>(name).ok().flatten().map(|i| (Value::Int(i), None)),
        };
        if let Some((v, list)) = value {
            set(name, v, None, list.as_ref());
        }
    }
}

impl<'a, 'i> Loader<'a, 'i> {
    /// An EspduTransform: a Transform the DIS runtime moves. Each instance is a transform node; the first one
    /// makes the runtime's record.
    pub(super) fn espdu_transform(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        let trs = super::trs_of(n)?;
        let world = world * trs.matrix();
        let id = self.scene.nodes.len() as u32;
        self.scene.nodes.push(TransformNode { parent: Some(self.node()), local: Local::Trs(trs), world });
        self.used_as(n, id);
        let index = match self.espdu_ids.get(&n.id()) {
            Some(&i) => i,
            None => {
                let mut e = Espdu::default();
                each_field(n, |f, v, text, list| {
                    e.set(f, v, text, list);
                });
                // The file's mode is the initial state, not a change: announced at the first frame.
                e.out.clear();
                e.net.announce = true;
                e.translation = trs.translation;
                e.rotation = trs.rotation;
                let i = self.scene.dis.espdus.len() as u32;
                self.scene.dis.espdus.push(e);
                self.espdu_ids.insert(n.id(), i);
                i
            }
        };
        self.scene.dis.espdus[index as usize].nodes.push(id);
        self.node_stack.push(id);
        let result = self.children(n, world, depth);
        self.node_stack.pop();
        result
    }

    /// A TransmitterPdu, SignalPdu or ReceiverPdu (it draws nothing).
    pub(super) fn radio_pdu(&mut self, n: Node<'a, 'i>, kind: RadioKind) {
        if self.radio_ids.contains_key(&n.id()) {
            return;
        }
        let mut r = Radio::new(kind);
        each_field(n, |f, v, text, list| r.set(f, v, text, list));
        r.out.clear();
        r.net.announce = true;
        self.radio_ids.insert(n.id(), self.scene.dis.radios.len() as u32);
        self.scene.dis.radios.push(r);
    }

    /// A DISEntityManager: its mappings, with their models loaded now, so an entity appears the frame its
    /// first PDU arrives.
    pub(super) fn entity_manager(&mut self, n: Node<'a, 'i>) -> Result<()> {
        let mut m = Manager {
            parent: self.node(),
            address: n.attribute("address").unwrap_or("localhost").to_owned(),
            port: n.field_or("port", 0i32)?.clamp(0, 65535) as u16,
            site: n.field_or("siteID", 0i32)?.clamp(0, 65535) as u16,
            application: n.field_or("applicationID", 0i32)?.clamp(0, 65535) as u16,
            ..Manager::default()
        };
        for c in elements(n) {
            let c = self.resolve(c)?;
            if c.name() != "DISEntityTypeMapping" {
                continue;
            }
            let mut key = [0u16; 7];
            for (k, f) in
                key.iter_mut().zip(["kind", "domain", "country", "category", "subcategory", "specific", "extra"])
            {
                *k = c.field_or(f, 0i32)?.clamp(0, 65535) as u16;
            }
            let model = if c.field_or("load", true)? {
                let urls: Vec<String> = c.field_or("url", Vec::new())?;
                self.load_child(c, &urls)?.map(|(scene, _)| scene)
            } else {
                None
            };
            m.mappings.push(Mapping { key, model });
        }
        self.manager_ids.insert(n.id(), self.scene.dis.managers.len() as u32);
        self.scene.dis.managers.push(m);
        Ok(())
    }

    /// After the event graph is wired: each DIS node learns its node there, and the runtime its frame.
    pub(super) fn finish_dis(&mut self, doc: &Document<'_>) {
        if self.scene.dis.is_empty() {
            return;
        }
        for (i, node) in self.scene.animation.nodes.iter().enumerate() {
            use crate::runtime::{AnimNode, Target};
            let dis = &mut self.scene.dis;
            match node {
                AnimNode::Target(Target::Espdu(e)) => dis.espdus[*e as usize].anim = Some(i as u32),
                AnimNode::Target(Target::DisRadio(r)) => dis.radios[*r as usize].anim = Some(i as u32),
                AnimNode::Target(Target::DisManager(m)) => dis.managers[*m as usize].anim = Some(i as u32),
                _ => {}
            }
        }
        // GeoOrigin's frame; else the live DIS demo's local origin; else geocentric scene coordinates.
        self.scene.dis.frame = if let Some(g) = self.inline.geo {
            Frame(g)
        } else if let Some(v) = doc
            .descendants()
            .find(|m| m.has_tag_name("MetadataDouble") && m.attribute("name") == Some("localOriginLatLonHeight"))
            .and_then(|m| m.field::<Vec<f64>>("value").ok().flatten())
            .filter(|v| v.len() >= 2)
        {
            Frame::local(v[0], v[1], v.get(2).copied().unwrap_or(0.0))
        } else {
            Frame::default()
        };
    }
}
