//! Deform ROUTEs (project extension, S4 on S6): a WGSL `Script` that reshapes a `GaussianSplats` cloud
//! inside the renderer's own per-splat pass, with no copy back to the CPU.
//!
//! ```xml
//! <GaussianSplats DEF='Raccoons' url='"racoonfamily.spz"'/>
//! <Script DEF='Blast' url='"disintegrate.wgsl"'>
//!   <field name='phase' type='SFFloat' accessType='inputOutput' value='0'/>
//!   <MetadataString name='deform' value='"Raccoons"'/>
//! </Script>
//! <ROUTE fromNode='Fade' fromField='value_changed' toNode='Blast' toField='phase'/>
//! ```
//!
//! The WGSL defines `fn deform(p: vec3f, i: u32) -> vec4f`: splat `i` at model-space `p` moves to `.xyz`,
//! and its opacity is multiplied by `.w`. It may read `du: array<vec4f, 16>`: `du[k]` is the Script's
//! k-th numeric field (SFFloat, SFInt32, SFBool, SFVec3f, in declaration order), updated by the events
//! ROUTEd into it, exactly as the compute ROUTE ABI v0 lays out its uniform from `u[1]`.
//! The renderer compiles it into `shaders/gpre.wgsl` for that cloud, so the sort and the SH colour use
//! the deformed positions. Cost: whatever the function costs, once per splat per frame.

use x3d_scene::Scene;
use x3d_scene::runtime::{EventCtx, ScriptHost, Value};
use x3d_scene::scene::ScriptField;

/// One deform Script.
#[derive(Debug, Clone)]
pub struct Deform {
    anim: u32,
    pub def: String,
    /// DEF of the GaussianSplats it reshapes.
    pub target: String,
    pub source: String,
    fields: Vec<ScriptField>,
    pub slots: [[f32; 4]; 16],
}

/// Hosts the deform Scripts of a scene: keeps their fields current from ROUTEd events.
#[derive(Debug, Default)]
pub struct DeformHost {
    pub deforms: Vec<Deform>,
    pub receipt: Vec<String>,
}

fn numeric(f: &ScriptField) -> bool {
    matches!(f.ty.as_str(), "SFFloat" | "SFInt32" | "SFBool" | "SFVec3f")
}

fn parse_slot(f: &ScriptField) -> [f32; 4] {
    let mut out = [0.0; 4];
    let words = f.value.split(|c: char| c.is_whitespace() || c == ',').filter(|w| !w.is_empty());
    for (o, w) in out.iter_mut().zip(words) {
        *o = match w {
            "true" | "TRUE" => 1.0,
            "false" | "FALSE" => 0.0,
            w => w.parse().unwrap_or(0.0),
        };
    }
    out
}

impl DeformHost {
    /// The WGSL Scripts of `scene` that carry `MetadataString name='deform'`. `load(url)` gives WGSL text.
    pub fn new(scene: &Scene, mut load: impl FnMut(&str) -> Option<String>) -> Self {
        let mut me = Self::default();
        for d in scene.scripts.iter().filter(|d| d.is_wgsl()) {
            let Some((_, v)) = d.meta.iter().find(|(n, _)| n == "deform") else { continue };
            let Some(target) = v.first().cloned() else {
                me.receipt.push(format!("Script {}: refused: deform names no GaussianSplats", d.def));
                continue;
            };
            let Some(source) = d.url.iter().find_map(|u| load(u.trim())) else {
                me.receipt.push(format!("Script {}: refused: no url loaded", d.def));
                continue;
            };
            if !source.contains("fn deform(") {
                me.receipt.push(format!("Script {}: refused: no `fn deform(p: vec3f, i: u32) -> vec4f`", d.def));
                continue;
            }
            let fields: Vec<ScriptField> = d.fields.iter().filter(|f| numeric(f)).cloned().collect();
            if fields.len() > 16 {
                me.receipt.push(format!("Script {}: refused: {} numeric fields, 16 fit", d.def, fields.len()));
                continue;
            }
            let mut slots = [[0.0; 4]; 16];
            for (k, f) in fields.iter().enumerate() {
                slots[k] = parse_slot(f);
            }
            me.deforms.push(Deform { anim: d.anim, def: d.def.clone(), target, source, fields, slots });
        }
        me
    }
}

impl ScriptHost for DeformHost {
    fn take_pending(&mut self) -> Vec<(u32, String, Value)> {
        Vec::new()
    }
    fn event(&mut self, node: u32, field: &str, value: Value, _now: f64) -> Vec<(String, Value)> {
        let name = x3d_scene::runtime::field_name(field);
        for d in self.deforms.iter_mut().filter(|d| d.anim == node) {
            if let Some(k) = d.fields.iter().position(|f| f.name == name && f.access != "outputOnly") {
                let s = match (d.fields[k].ty.as_str(), value) {
                    ("SFFloat", Value::Float(x)) => [x, 0.0, 0.0, 0.0],
                    ("SFInt32", Value::Int(x)) => [x as f32, 0.0, 0.0, 0.0],
                    ("SFBool", Value::Bool(b)) => [f32::from(u8::from(b)), 0.0, 0.0, 0.0],
                    ("SFVec3f", Value::Vec3(p)) => [p.x, p.y, p.z, 0.0],
                    _ => continue,
                };
                d.slots[k] = s;
            }
        }
        Vec::new()
    }
}

/// Two script hosts as one (e.g. a [`crate::compute::ComputeHost`] and a [`DeformHost`]): every event goes
/// to both; each answers only for its own Scripts.
pub struct Both<'a>(pub &'a mut dyn ScriptHost, pub &'a mut dyn ScriptHost);

impl std::fmt::Debug for Both<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Both")
    }
}

impl ScriptHost for Both<'_> {
    fn take_pending(&mut self) -> Vec<(u32, String, Value)> {
        let mut v = self.0.take_pending();
        v.extend(self.1.take_pending());
        v
    }
    fn event(&mut self, node: u32, field: &str, value: Value, now: f64) -> Vec<(String, Value)> {
        let mut v = self.0.event(node, field, value, now);
        v.extend(self.1.event(node, field, value, now));
        v
    }
    fn take_pending_with(&mut self, ctx: &mut EventCtx<'_>) -> Vec<(u32, String, Value)> {
        let mut v = self.0.take_pending_with(ctx);
        v.extend(self.1.take_pending_with(ctx));
        v
    }
    fn event_with(
        &mut self,
        node: u32,
        field: &str,
        value: Value,
        now: f64,
        ctx: &mut EventCtx<'_>,
    ) -> Vec<(String, Value)> {
        let mut v = self.0.event_with(node, field, value, now, ctx);
        v.extend(self.1.event_with(node, field, value, now, ctx));
        v
    }
    fn events_processed_with(&mut self, node: u32, now: f64, ctx: &mut EventCtx<'_>) -> Vec<(String, Value)> {
        let mut v = self.0.events_processed_with(node, now, ctx);
        v.extend(self.1.events_processed_with(node, now, ctx));
        v
    }
}
