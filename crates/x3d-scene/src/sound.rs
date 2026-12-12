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

/// The fields of Sound-component nodes that events change (ROUTE targets and Script reads), with their types.
pub const LIVE_FIELDS: &[(&str, &str)] = &[
    ("gain", "SFFloat"),
    ("intensity", "SFFloat"),
    ("enabled", "SFBool"),
    ("frequency", "SFFloat"),
    ("detune", "SFFloat"),
    ("qualityFactor", "SFFloat"),
    ("delayTime", "SFTime"),
    ("playbackRate", "SFFloat"),
    ("pitch", "SFFloat"),
    ("loop", "SFBool"),
    ("startTime", "SFTime"),
    ("stopTime", "SFTime"),
    ("pauseTime", "SFTime"),
    ("resumeTime", "SFTime"),
    ("threshold", "SFFloat"),
    ("knee", "SFFloat"),
    ("ratio", "SFFloat"),
    ("attack", "SFTime"),
    ("release", "SFTime"),
    ("location", "SFVec3f"),
    ("direction", "SFVec3f"),
    ("referenceDistance", "SFFloat"),
    ("maxDistance", "SFFloat"),
    ("rolloffFactor", "SFFloat"),
    ("coneOuterGain", "SFFloat"),
    ("type", "SFString"),
];

/// A Sound field an event changed: the host applies it to the node it built for `def`
/// (`web/sound.mjs` sets the matching AudioParam).
#[derive(Debug, Clone, PartialEq)]
pub struct SoundEvent {
    pub def: String,
    pub field: String,
    /// The new value as X3D text (`"0.42"`, `"true"`, `"1 2 3"`).
    pub value: String,
}

/// An event value as X3D field text.
pub fn value_text(v: crate::runtime::Value, pool: &crate::runtime::Pool) -> String {
    use crate::runtime::Value as V;
    match v {
        V::Bool(b) => b.to_string(),
        V::Int(i) => i.to_string(),
        V::Float(f) => f.to_string(),
        V::Time(t) => t.to_string(),
        V::Vec2(p) => format!("{} {}", p.x, p.y),
        V::Vec3(p) => format!("{} {} {}", p.x, p.y, p.z),
        V::Vec3d(p) => format!("{} {} {}", p.x, p.y, p.z),
        V::Vec4(p) => format!("{} {} {} {}", p.x, p.y, p.z, p.w),
        V::Rotation(q) => {
            let (axis, angle) = q.to_axis_angle();
            format!("{} {} {} {}", axis.x, axis.y, axis.z, angle)
        }
        V::Str(_) => format!("\"{}\"", pool.text(v).unwrap_or_default()),
        V::List(_) => String::new(),
    }
}

/// The first node named `def` in `graphs` (a DEF is one node, however often it is USEd).
pub fn find<'g>(graphs: &'g [SoundGraph], def: &str) -> Option<&'g AudioNode> {
    fn walk<'g>(n: &'g AudioNode, def: &str) -> Option<&'g AudioNode> {
        if n.def.as_deref() == Some(def) {
            return Some(n);
        }
        n.inputs.iter().find_map(|i| walk(i, def))
    }
    graphs.iter().find_map(|g| walk(&g.root, def))
}

/// Set `field` to `value` on every node named `def` (USEs repeat the DEF's node in each graph).
pub fn set_field(graphs: &mut [SoundGraph], def: &str, field: &str, value: &str) -> bool {
    fn walk(n: &mut AudioNode, def: &str, field: &str, value: &str) -> bool {
        let mut hit = false;
        if n.def.as_deref() == Some(def) {
            n.fields.insert(field.to_owned(), value.to_owned());
            hit = true;
        }
        for i in &mut n.inputs {
            hit |= walk(i, def, field, value);
        }
        hit
    }
    let mut hit = false;
    for g in graphs {
        hit |= walk(&mut g.root, def, field, value);
    }
    hit
}

/// Events as JSON for a JS host: `[["Vol3","gain","0.8"],…]`.
pub fn events_json(events: &[SoundEvent]) -> String {
    let mut out = String::from("[");
    for (i, e) in events.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('[');
        json_str(&e.def, &mut out);
        out.push(',');
        json_str(&e.field, &mut out);
        out.push(',');
        json_str(&e.value, &mut out);
        out.push(']');
    }
    out.push(']');
    out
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

/// The room the acoustic surfaces enclose, for a host's late reverb: Sabine's formula gives the
/// reverberation time of the box the surfaces span, and their reflected energy how loud it is. The
/// first reflections are traced per surface ([`paths`]).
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

/// Sound's speed in air, m/s.
pub const SPEED_OF_SOUND: f32 = 343.0;
/// Echoes kept per source (the loudest), so a host can keep a fixed set of taps.
pub const MAX_ECHOES: usize = 6;
/// Acoustic triangles looked at per source and frame, at most.
pub const MAX_ACOUSTIC_TRIANGLES: usize = 65_536;

/// One first-order specular reflection: the sound as if from the source's mirror image in a surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Echo {
    /// Seconds after the direct sound: (|image − listener| − |source − listener|) / c.
    pub delay: f32,
    /// Amplitude relative to the source's, before distance: √(specular energy fraction) times the
    /// transmission along the reflected path; the host's panner at `image` applies the distance.
    pub gain: f32,
    pub image: Vec3,
}

/// How a source reaches the listener through the acoustic surfaces: the direct path's transmission
/// (√ of each crossed surface's `refraction`, 0 for an opaque one) and the loudest echoes.
#[derive(Debug, Clone, PartialEq)]
pub struct Paths {
    pub transmission: f32,
    pub echoes: Vec<Echo>,
}

/// The surfaces' triangles in the world, with their AcousticProperties.
fn acoustic_triangles(scene: &crate::Scene) -> Vec<([Vec3; 3], AcousticSurface)> {
    let mut out = Vec::new();
    for a in &scene.acoustics {
        let Some(d) = scene.draws.get(a.draw as usize) else { continue };
        if d.mesh.topology != crate::Topology::Triangles {
            continue;
        }
        let p = |i: u32| d.transform.transform_point3(Vec3::from(d.mesh.vertices[i as usize].position));
        for t in d.mesh.indices.chunks_exact(3) {
            if out.len() >= MAX_ACOUSTIC_TRIANGLES {
                return out;
            }
            out.push(([p(t[0]), p(t[1]), p(t[2])], *a));
        }
    }
    out
}

/// Where the segment a → b crosses triangle `t` (Möller–Trumbore), as a fraction of the way, ends excluded.
fn crossing(a: Vec3, b: Vec3, t: &[Vec3; 3]) -> Option<f32> {
    let dir = b - a;
    let (e1, e2) = (t[1] - t[0], t[2] - t[0]);
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let s = a - t[0];
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let f = e2.dot(q) * inv;
    (f > 1e-4 && f < 1.0 - 1e-4).then_some(f)
}

/// Amplitude through the surfaces the segment crosses, skipping triangle `skip`: the product of
/// √refraction (each a fraction of energy).
fn through(tris: &[([Vec3; 3], AcousticSurface)], a: Vec3, b: Vec3, skip: Option<usize>) -> f32 {
    let mut g = 1.0f32;
    for (i, (t, s)) in tris.iter().enumerate() {
        if Some(i) != skip && crossing(a, b, t).is_some() {
            g *= s.refraction.clamp(0.0, 1.0).sqrt();
            if g == 0.0 {
                break;
            }
        }
    }
    g
}

/// Image-source acoustics (first order) for a source at `source` heard at `listener`: each surface
/// mirrors the source; where the line from the image to the listener passes through that surface's
/// triangle, the sound reflects there, `specular` of it (19775-1 16.4.2). The diffuse share and the
/// higher orders are the late reverb ([`Room`]). Refraction lets sound through surfaces; absorption
/// takes it away.
pub fn paths(scene: &crate::Scene, source: Vec3, listener: Vec3) -> Paths {
    let tris = acoustic_triangles(scene);
    let direct = source.distance(listener);
    let mut echoes = Vec::new();
    for (i, (t, s)) in tris.iter().enumerate() {
        let n = (t[1] - t[0]).cross(t[2] - t[0]);
        let Some(n) = n.try_normalize() else { continue };
        let side = (source - t[0]).dot(n);
        // Source and listener on opposite sides (or on the surface): no bounce here.
        if side * (listener - t[0]).dot(n) <= 0.0 {
            continue;
        }
        let image = source - 2.0 * side * n;
        if crossing(image, listener, t).is_none() {
            continue;
        }
        let energy = (s.specular.max(0.0)).min((1.0 - s.absorption - s.refraction).max(0.0));
        if energy <= 0.0 {
            continue;
        }
        // The bounce point, and what the two legs pass through on the way.
        let f = crossing(image, listener, t).unwrap_or(0.5);
        let hit = image + (listener - image) * f;
        let gain = energy.sqrt() * through(&tris, source, hit, Some(i)) * through(&tris, hit, listener, Some(i));
        if gain > 1e-4 {
            echoes.push(Echo { delay: (image.distance(listener) - direct).max(0.0) / SPEED_OF_SOUND, gain, image });
        }
    }
    // The loudest as heard: gain over the path length.
    echoes.sort_by(|a, b| {
        let loud = |e: &Echo| e.gain / e.image.distance(listener).max(1.0);
        loud(b).total_cmp(&loud(a))
    });
    echoes.truncate(MAX_ECHOES);
    Paths { transmission: through(&tris, source, listener, None), echoes }
}

/// Where the scene's listener is: a ListenerPointSource that does not track the view, or else the camera.
pub fn listener(scene: &crate::Scene, camera: Vec3) -> Vec3 {
    scene
        .sounds
        .iter()
        .find(|g| {
            g.root.kind == "ListenerPointSource"
                && g.root.fields.get("trackCurrentView").is_none_or(|v| v.trim() != "true")
        })
        .map_or(camera, |g| {
            g.root.fields.get("position").and_then(|s| parse_vec3(s)).unwrap_or(Vec3::new(0.0, 0.0, 10.0))
        })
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
