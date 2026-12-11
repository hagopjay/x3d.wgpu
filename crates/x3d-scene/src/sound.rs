//! X3D 4 Sound (ISO/IEC 19775-1, clause 16): the audio graph, as data.
//!
//! This crate draws no sound. It reads every Sound-component node into a tree
//! ([`SoundGraph`]) that a host plays: the browser host (`web/sound.mjs`) maps
//! it one to one onto Web Audio, which is the model X3D 4's Sound component was
//! written against. Each graph remembers the transform-tree node it sits under,
//! so a host reads its position from `Scene::nodes[node].world` every frame and
//! ROUTEd Transforms move the sound with the picture.
//!
//! In X3D 4 a processing node's `children` are its *inputs*: a SpatialSound
//! holding a BiquadFilter holding an OscillatorSource is the chain
//! oscillator → filter → panner → destination.

use glam::{Mat4, Vec3};
use std::collections::BTreeMap;

/// Every node of the Sound component that [`SoundGraph`] carries.
pub const SOUND_NODES: &[&str] = &[
    // roots: where a graph ends
    "Sound",
    "SpatialSound",
    "AudioDestination",
    "StreamAudioDestination",
    "ListenerPointSource",
    // sources
    "AudioClip",
    "BufferAudioSource",
    "OscillatorSource",
    "MicrophoneSource",
    "StreamAudioSource",
    "PeriodicWave",
    // processing
    "Analyser",
    "BiquadFilter",
    "ChannelMerger",
    "ChannelSelector",
    "ChannelSplitter",
    "Convolver",
    "Delay",
    "DynamicsCompressor",
    "Gain",
    "WaveShaper",
];

/// Nodes that end a graph (they are visited where they sit in the scene).
pub const SOUND_ROOTS: &[&str] =
    &["Sound", "SpatialSound", "AudioDestination", "StreamAudioDestination", "ListenerPointSource"];

pub fn is_sound_node(name: &str) -> bool {
    SOUND_NODES.contains(&name)
}

/// One node of an audio graph: its X3D name, DEF, fields as written, and inputs.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioNode {
    pub kind: String,
    pub def: Option<String>,
    /// Attribute text as authored (DEF, USE and containerField left out); the host parses it.
    pub fields: BTreeMap<String, String>,
    /// Upstream nodes (X3D `children`, and a legacy Sound's `source`).
    pub inputs: Vec<AudioNode>,
}

/// One root of the audio graph and where it sits.
#[derive(Debug, Clone, PartialEq)]
pub struct SoundGraph {
    pub root: AudioNode,
    /// Index into `Scene::nodes`: the Transform it is under (0 = scene root).
    pub node: u32,
}

impl SoundGraph {
    /// The emitter's world position and direction, from `location` and `direction`
    /// under the transform `world` (pass `scene.nodes[g.node].world`).
    pub fn pose(&self, world: Mat4) -> (Vec3, Vec3) {
        let v = |name: &str, d: Vec3| self.root.fields.get(name).and_then(|s| parse_vec3(s)).unwrap_or(d);
        let loc = world.transform_point3(v("location", Vec3::ZERO));
        let dir = world.transform_vector3(v("direction", Vec3::Z)).normalize_or_zero();
        (loc, dir)
    }
}

/// A surface's X3D 4 AcousticProperties (19775-1 16.4.2): how it treats sound that reaches it,
/// each a fraction of the incoming energy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticSurface {
    /// The draw it covers (index into `Scene::draws`).
    pub draw: u32,
    pub absorption: f32,
    pub diffuse: f32,
    pub refraction: f32,
    pub specular: f32,
}

/// The room the acoustic surfaces enclose, for a host's reverb: no per-surface reflections are
/// traced; instead Sabine's formula gives the reverberation time of the box the surfaces span,
/// and their reflected energy gives how loud the reverb is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Room {
    /// Seconds for the sound to fall by 60 dB: 0.161 V / Σ Sᵢ αᵢ, kept to 0.05…10 s.
    pub rt60: f32,
    /// Reverb level, 0…1: the area-weighted share of energy the surfaces reflect,
    /// `(1 − absorption − refraction) × min(1, specular + diffuse)`.
    pub wet: f32,
    /// The box's volume, m³, and the surfaces' area, m².
    pub volume: f32,
    pub area: f32,
}

impl Room {
    pub const MIN_RT60: f32 = 0.05;
    pub const MAX_RT60: f32 = 10.0;

    /// The room of a scene's acoustic surfaces (`None` without any, or when they enclose no volume).
    pub fn of(scene: &crate::Scene) -> Option<Self> {
        let mut bounds = crate::scene::Aabb::EMPTY;
        let (mut area, mut absorbed, mut reflected) = (0.0f32, 0.0f32, 0.0f32);
        for a in &scene.acoustics {
            let Some(d) = scene.draws.get(a.draw as usize) else { continue };
            bounds = bounds.union(d.world_bounds());
            let s = surface_area(d);
            let alpha = a.absorption.clamp(0.0, 1.0);
            area += s;
            absorbed += s * alpha;
            reflected += s
                * (1.0 - alpha - a.refraction.clamp(0.0, 1.0)).max(0.0)
                * (a.specular.max(0.0) + a.diffuse.max(0.0)).min(1.0);
        }
        let size = bounds.size();
        let volume = size.x * size.y * size.z;
        // NaN sizes fail these too.
        let enclosed = volume > 1e-3 && area > 0.0;
        if bounds.is_empty() || !enclosed {
            return None;
        }
        let rt60 = (0.161 * volume / absorbed.max(1e-6)).clamp(Self::MIN_RT60, Self::MAX_RT60);
        Some(Self { rt60, wet: (reflected / area).clamp(0.0, 1.0), volume, area })
    }

    /// As JSON for `web/sound.mjs` (`null` for no room).
    pub fn json(room: Option<Self>) -> String {
        room.map_or_else(
            || "null".to_owned(),
            |r| format!("{{\"rt60\":{},\"wet\":{},\"volume\":{},\"area\":{}}}", r.rt60, r.wet, r.volume, r.area),
        )
    }
}

/// A triangle mesh's area in the world (lines and points have none).
fn surface_area(d: &crate::Draw) -> f32 {
    if d.mesh.topology != crate::Topology::Triangles {
        return 0.0;
    }
    let p = |i: u32| d.transform.transform_point3(Vec3::from(d.mesh.vertices[i as usize].position));
    d.mesh.indices.chunks_exact(3).map(|t| (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).length() * 0.5).sum()
}

fn parse_vec3(s: &str) -> Option<Vec3> {
    let mut it = s.split(|c: char| c.is_whitespace() || c == ',').filter(|t| !t.is_empty()).map(str::parse::<f32>);
    match (it.next(), it.next(), it.next()) {
        (Some(Ok(x)), Some(Ok(y)), Some(Ok(z))) => Some(Vec3::new(x, y, z)),
        _ => None,
    }
}

/// All graphs as JSON, for a JS host: `[{"node":0,"root":{"kind":..,"def":..,"fields":{..},"inputs":[..]}}]`.
pub fn to_json(graphs: &[SoundGraph]) -> String {
    let mut out = String::from("[");
    for (i, g) in graphs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{{\"node\":{},\"root\":", g.node));
        node_json(&g.root, &mut out);
        out.push('}');
    }
    out.push(']');
    out
}

fn node_json(n: &AudioNode, out: &mut String) {
    out.push_str("{\"kind\":");
    json_str(&n.kind, out);
    out.push_str(",\"def\":");
    match &n.def {
        Some(d) => json_str(d, out),
        None => out.push_str("null"),
    }
    out.push_str(",\"fields\":{");
    for (i, (k, v)) in n.fields.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_str(k, out);
        out.push(':');
        json_str(v, out);
    }
    out.push_str("},\"inputs\":[");
    for (i, c) in n.inputs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        node_json(c, out);
    }
    out.push_str("]}");
}

fn json_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_escapes_and_nests() {
        let g = SoundGraph {
            node: 2,
            root: AudioNode {
                kind: "SpatialSound".into(),
                def: Some("a\"b".into()),
                fields: BTreeMap::from([("location".into(), "1 2 3".into())]),
                inputs: vec![AudioNode { kind: "Gain".into(), def: None, fields: BTreeMap::new(), inputs: vec![] }],
            },
        };
        assert_eq!(
            to_json(std::slice::from_ref(&g)),
            r#"[{"node":2,"root":{"kind":"SpatialSound","def":"a\"b","fields":{"location":"1 2 3"},"inputs":[{"kind":"Gain","def":null,"fields":{},"inputs":[]}]}}]"#
        );
        let (p, _) = g.pose(Mat4::from_translation(Vec3::X));
        assert_eq!(p, Vec3::new(2.0, 2.0, 3.0));
    }
}
