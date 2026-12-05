//! Smart-asset GLB (project extension, S5): a `.glb` that carries the X3D it came from.
//! Written by `tools/x3d_pack.py`; see its docstring for the layout.
//!
//! [`read_glb`] returns the X3D text and the Wasm files its Scripts name. Hashes and
//! lengths are checked against what the file declares. A mismatch is an error, not
//! a warning: a smart asset whose source does not match its own record is not
//! loaded. The x3dprov chain inside the X3D is not checked here; `tools/x3d_pack.py
//! verify` checks it.

use sha2::{Digest, Sha256};
use std::io::Read;

/// What a smart-asset GLB carries besides its glTF.
#[derive(Debug, Clone, PartialEq)]
pub struct SmartAsset {
    /// The X3D, as packed (x3dprov metas included).
    pub source: String,
    /// (url as the Script names it, bytes), in pack order.
    pub scripts: Vec<(String, Vec<u8>)>,
    /// The glTF JSON chunk, unparsed.
    pub gltf: String,
}

impl SmartAsset {
    /// The bytes of a Script url, for `ScriptRunner::new`'s loader.
    pub fn script(&self, url: &str) -> Option<Vec<u8>> {
        self.scripts.iter().find(|(u, _)| u == url).map(|(_, b)| b.clone())
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn u32_at(b: &[u8], at: usize) -> Result<u32, String> {
    b.get(at..at + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])).ok_or_else(|| "truncated GLB".to_owned())
}

/// Read a smart-asset GLB. Errors name what is wrong.
pub fn read_glb(glb: &[u8]) -> Result<SmartAsset, String> {
    if glb.get(0..4) != Some(b"glTF") || u32_at(glb, 4)? != 2 || u32_at(glb, 8)? as usize != glb.len() {
        return Err("not a GLB v2 (or its length is wrong)".into());
    }
    let jl = u32_at(glb, 12)? as usize;
    if glb.get(16..20) != Some(b"JSON") {
        return Err("first chunk is not JSON".into());
    }
    let json = std::str::from_utf8(glb.get(20..20 + jl).ok_or("truncated JSON chunk")?).map_err(|e| e.to_string())?;
    let at = 20 + jl;
    let bin: &[u8] = if at < glb.len() {
        let bl = u32_at(glb, at)? as usize;
        if glb.get(at + 4..at + 8) != Some(b"BIN\0") {
            return Err("second chunk is not BIN".into());
        }
        glb.get(at + 8..at + 8 + bl).ok_or("truncated BIN chunk")?
    } else {
        &[]
    };
    let g: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let view = |i: &serde_json::Value| -> Result<&[u8], String> {
        let v = &g["bufferViews"][i.as_u64().ok_or("bufferView is not an index")? as usize];
        let (o, l) = (v["byteOffset"].as_u64().unwrap_or(0) as usize, v["byteLength"].as_u64().unwrap_or(0) as usize);
        bin.get(o..o + l).ok_or_else(|| "bufferView outside the BIN chunk".to_owned())
    };
    let check = |what: &str, data: &[u8], e: &serde_json::Value| -> Result<(), String> {
        if e["sha256"].as_str() != Some(hex(&Sha256::digest(data)).as_str())
            || e["byteLength"].as_u64() != Some(data.len() as u64)
        {
            return Err(format!("{what}: sha256 or length differs from the declared value"));
        }
        Ok(())
    };
    let s = &g["extensions"]["EXT_x3d_source"];
    if s.is_null() {
        return Err("no EXT_x3d_source: not a smart asset".into());
    }
    if s["encoding"].as_str() != Some("gzip") {
        return Err("EXT_x3d_source: only gzip encoding is read".into());
    }
    let mut source = Vec::new();
    flate2::read::GzDecoder::new(view(&s["bufferView"])?)
        .read_to_end(&mut source)
        .map_err(|e| format!("EXT_x3d_source does not gunzip: {e}"))?;
    check("EXT_x3d_source", &source, s)?;
    let mut scripts = Vec::new();
    if let Some(list) = g["extensions"]["EXT_x3d_script"]["scripts"].as_array() {
        for e in list {
            let url = e["url"].as_str().ok_or("EXT_x3d_script entry without a url")?.to_owned();
            let b = view(&e["bufferView"])?.to_vec();
            check(&format!("EXT_x3d_script {url}"), &b, e)?;
            scripts.push((url, b));
        }
    }
    Ok(SmartAsset { source: String::from_utf8(source).map_err(|e| e.to_string())?, scripts, gltf: json.to_owned() })
}
