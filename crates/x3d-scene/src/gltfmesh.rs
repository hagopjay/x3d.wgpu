//! Binary glTF 2.0 (`.glb`) as mesh data for InlineGeometry: the geometry of every triangle primitive in the
//! default scene, with node transforms applied, merged into one [`Polygons`].
//!
//! Kept: POSITION, NORMAL and TEXCOORD_0 (float, or normalized unsigned byte/short texcoords), indices
//! (u8/u16/u32, or none), `byteStride`, node `matrix` or translation/rotation/scale. glTF is Y-up, right-handed,
//! metres, like X3D, so positions are used as they are; texture `v` is flipped (`t = 1 - v`) because glTF's image
//! origin is top-left and X3D's is bottom-left. A mirroring node transform flips the winding back.
//!
//! Not kept: materials and images (the X3D `Appearance` decides them), skins, morph targets, points and lines,
//! KHR_mesh_quantization positions, Draco/meshopt compression (refused with a message), and external
//! `buffers[].uri` (a `.glb` carries its own BIN chunk).
//!
//! Every accessor is checked against its buffer view and the BIN chunk before it is read, and the merged corner
//! count against [`crate::meshfile::MAX_CORNERS`], so a header cannot ask for more than the file holds.

use glam::{Mat3, Mat4, Quat, Vec3};
use serde_json::Value;

use crate::geometry::{Binding, Polygons};
use crate::meshfile::MAX_CORNERS;

const MAGIC: &[u8; 4] = b"glTF";

fn u32_at(b: &[u8], at: usize) -> Result<u32, String> {
    b.get(at..at + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])).ok_or_else(|| "truncated GLB".to_owned())
}

/// Split a GLB into its JSON and BIN chunks.
fn chunks(glb: &[u8]) -> Result<(Value, &[u8]), String> {
    if glb.len() < 20 || &glb[..4] != MAGIC {
        return Err("not a GLB (no glTF magic)".into());
    }
    if u32_at(glb, 4)? != 2 {
        return Err("GLB version is not 2".into());
    }
    let total = (u32_at(glb, 8)? as usize).min(glb.len());
    let (mut json, mut bin): (Option<Value>, &[u8]) = (None, &[]);
    let mut at = 12;
    while at + 8 <= total {
        let len = u32_at(glb, at)? as usize;
        let kind = &glb[at + 4..at + 8];
        let body = glb.get(at + 8..at + 8 + len).ok_or("GLB chunk runs past the end of the file")?;
        match kind {
            b"JSON" => json = Some(serde_json::from_slice(body).map_err(|e| format!("GLB JSON: {e}"))?),
            b"BIN\0" if bin.is_empty() => bin = body,
            _ => {}
        }
        at += 8 + len.next_multiple_of(4);
    }
    Ok((json.ok_or("GLB without a JSON chunk")?, bin))
}

fn idx(v: &Value, key: &str) -> Option<usize> {
    // `as usize` would truncate a 64-bit number on a 32-bit target (wasm32): refuse what does not fit.
    usize::try_from(v.get(key)?.as_u64()?).ok()
}

/// Where accessor `a` starts in the BIN chunk and where its bufferView ends, checked: offsets come from the file,
/// so sums that overflow, and views that end past the chunk, are refused rather than wrapped.
fn span(view: &Value, a: &Value, bin: &[u8], accessor: usize) -> Result<(usize, usize), String> {
    let past = || format!("accessor {accessor} runs past its bufferView or the BIN chunk");
    let view_start = idx(view, "byteOffset").unwrap_or(0);
    let view_end = view_start
        .checked_add(idx(view, "byteLength").ok_or("bufferView without byteLength")?)
        .filter(|&e| e <= bin.len())
        .ok_or_else(past)?;
    let start = view_start.checked_add(idx(a, "byteOffset").unwrap_or(0)).ok_or_else(past)?;
    Ok((start, view_end))
}

/// One accessor, read as f32 rows of `width` components (normalized integers scaled to 0..1).
fn read_floats(gltf: &Value, bin: &[u8], accessor: usize, width: usize) -> Result<Vec<f32>, String> {
    let a = gltf["accessors"].get(accessor).ok_or(format!("accessor {accessor} does not exist"))?;
    let count = idx(a, "count").ok_or("accessor without count")?;
    let comps = match a["type"].as_str() {
        Some("SCALAR") => 1,
        Some("VEC2") => 2,
        Some("VEC3") => 3,
        Some("VEC4") => 4,
        t => return Err(format!("accessor {accessor}: type {t:?} is not read here")),
    };
    if comps != width {
        return Err(format!("accessor {accessor}: {comps} components, {width} wanted"));
    }
    let ctype = a["componentType"].as_u64().unwrap_or(0);
    let normalized = a["normalized"].as_bool().unwrap_or(false);
    let size = match (ctype, normalized) {
        (5126, _) => 4,
        (5121, true) => 1,
        (5123, true) => 2,
        _ => {
            return Err(format!(
                "accessor {accessor}: componentType {ctype} (normalized {normalized}) is not read here"
            ));
        }
    };
    if count.saturating_mul(width) > MAX_CORNERS * 4 {
        return Err(format!("accessor {accessor}: {count} elements is over the limit"));
    }
    let Some(view_i) = idx(a, "bufferView") else {
        return Ok(vec![0.0; count * width]); // all zeros, as the spec says (sparse is not applied)
    };
    let view = gltf["bufferViews"].get(view_i).ok_or(format!("bufferView {view_i} does not exist"))?;
    if idx(view, "buffer").unwrap_or(0) != 0 {
        return Err("only buffer 0 (the GLB BIN chunk) is read".into());
    }
    let (start, view_end) = span(view, a, bin, accessor)?;
    let elem = size * width;
    let stride = idx(view, "byteStride").filter(|&s| s > 0).unwrap_or(elem);
    if count > 0 {
        let last = stride.checked_mul(count - 1).and_then(|r| r.checked_add(start)).and_then(|r| r.checked_add(elem));
        if last.is_none_or(|l| l > view_end) {
            return Err(format!("accessor {accessor} runs past its bufferView or the BIN chunk"));
        }
    }
    let mut out = Vec::with_capacity(count * width);
    for i in 0..count {
        let row = start + i * stride;
        for c in 0..width {
            let at = row + c * size;
            out.push(match size {
                4 => f32::from_le_bytes([bin[at], bin[at + 1], bin[at + 2], bin[at + 3]]),
                2 => f32::from(u16::from_le_bytes([bin[at], bin[at + 1]])) / 65535.0,
                _ => f32::from(bin[at]) / 255.0,
            });
        }
    }
    Ok(out)
}

fn read_indices(gltf: &Value, bin: &[u8], accessor: usize, vertices: usize) -> Result<Vec<u32>, String> {
    let a = gltf["accessors"].get(accessor).ok_or(format!("accessor {accessor} does not exist"))?;
    let count = idx(a, "count").ok_or("accessor without count")?;
    let size = match a["componentType"].as_u64() {
        Some(5121) => 1,
        Some(5123) => 2,
        Some(5125) => 4,
        t => return Err(format!("index accessor componentType {t:?}")),
    };
    if count > MAX_CORNERS {
        return Err(format!("{count} indices is over the limit"));
    }
    let view_i = idx(a, "bufferView").ok_or("index accessor without bufferView")?;
    let view = gltf["bufferViews"].get(view_i).ok_or(format!("bufferView {view_i} does not exist"))?;
    let (start, view_end) = span(view, a, bin, accessor)?;
    let end = start.checked_add(count * size).filter(|&e| e <= view_end);
    let Some(end) = end else {
        return Err("index accessor runs past its bufferView or the BIN chunk".into());
    };
    let b = &bin[start..end];
    let out: Vec<u32> = match size {
        1 => b.iter().map(|&x| u32::from(x)).collect(),
        2 => b.chunks_exact(2).map(|c| u32::from(u16::from_le_bytes([c[0], c[1]]))).collect(),
        _ => b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
    };
    if let Some(&bad) = out.iter().find(|&&i| i as usize >= vertices) {
        return Err(format!("index {bad} is out of range (only {vertices} vertices)"));
    }
    Ok(out)
}

fn floats(v: &Value) -> Option<Vec<f32>> {
    v.as_array()?.iter().map(|x| x.as_f64().map(|f| f as f32)).collect()
}

fn local_matrix(node: &Value) -> Mat4 {
    if let Some(m) = floats(&node["matrix"]).filter(|m| m.len() == 16) {
        return Mat4::from_cols_slice(&m);
    }
    let t = floats(&node["translation"]).filter(|v| v.len() == 3).map_or(Vec3::ZERO, |v| Vec3::new(v[0], v[1], v[2]));
    let r = floats(&node["rotation"])
        .filter(|v| v.len() == 4)
        .map_or(Quat::IDENTITY, |v| Quat::from_xyzw(v[0], v[1], v[2], v[3]).normalize());
    let s = floats(&node["scale"]).filter(|v| v.len() == 3).map_or(Vec3::ONE, |v| Vec3::new(v[0], v[1], v[2]));
    Mat4::from_scale_rotation_translation(s, r, t)
}

/// Read a GLB's triangle geometry into one [`Polygons`] (per-corner normals and texture coordinates when every
/// primitive has them).
pub fn read(glb: &[u8]) -> Result<Polygons, String> {
    let (gltf, bin) = chunks(glb)?;
    for ext in gltf["extensionsRequired"].as_array().into_iter().flatten() {
        let e = ext.as_str().unwrap_or("?");
        if matches!(e, "KHR_draco_mesh_compression" | "EXT_meshopt_compression" | "KHR_mesh_quantization") {
            return Err(format!("{e} is required and not supported"));
        }
    }
    let scene_i = idx(&gltf, "scene").unwrap_or(0);
    let roots: Vec<usize> = match gltf["scenes"].get(scene_i) {
        Some(s) => s["nodes"].as_array().into_iter().flatten().filter_map(|n| n.as_u64().map(|x| x as usize)).collect(),
        None => (0..gltf["nodes"].as_array().map_or(0, Vec::len)).collect(),
    };
    let (mut points, mut faces) = (Vec::<Vec3>::new(), Vec::<Vec<u32>>::new());
    let (mut normals, mut texcoords) = (Vec::<Vec<Vec3>>::new(), Vec::<Vec<Vec3>>::new());
    let (mut all_n, mut all_t) = (true, true);
    let mut stack: Vec<(usize, Mat4, usize)> = roots.into_iter().map(|n| (n, Mat4::IDENTITY, 0)).collect();
    while let Some((ni, parent, depth)) = stack.pop() {
        if depth > 64 {
            return Err("node hierarchy deeper than 64 (or a cycle)".into());
        }
        let node = gltf["nodes"].get(ni).ok_or(format!("node {ni} does not exist"))?;
        let world = parent * local_matrix(node);
        for c in node["children"].as_array().into_iter().flatten() {
            if let Some(c) = c.as_u64() {
                stack.push((c as usize, world, depth + 1));
            }
        }
        let Some(mi) = idx(node, "mesh") else { continue };
        let mesh = gltf["meshes"].get(mi).ok_or(format!("mesh {mi} does not exist"))?;
        let nmat = Mat3::from_mat4(world).inverse().transpose();
        let flip = Mat3::from_mat4(world).determinant() < 0.0;
        for prim in mesh["primitives"].as_array().into_iter().flatten() {
            if prim["mode"].as_u64().unwrap_or(4) != 4 {
                continue; // points, lines and strips are not InlineGeometry triangles
            }
            let attrs = &prim["attributes"];
            let pos_i = idx(attrs, "POSITION").ok_or("primitive without POSITION")?;
            let pos = read_floats(&gltf, bin, pos_i, 3)?;
            let nv = pos.len() / 3;
            let nor = idx(attrs, "NORMAL").map(|a| read_floats(&gltf, bin, a, 3)).transpose()?;
            let uv = idx(attrs, "TEXCOORD_0").map(|a| read_floats(&gltf, bin, a, 2)).transpose()?;
            // glTF: every attribute of a primitive has the same count. One that is shorter would be read past
            // its end by the vertex indices below.
            for (name, values, width) in [("NORMAL", &nor, 3), ("TEXCOORD_0", &uv, 2)] {
                if let Some(v) = values {
                    if v.len() != nv * width {
                        return Err(format!("{name} has {} elements for {nv} vertices", v.len() / width));
                    }
                }
            }
            let ind = match idx(prim, "indices") {
                Some(a) => read_indices(&gltf, bin, a, nv)?,
                None => (0..nv as u32).collect(),
            };
            if points.len() + nv > MAX_CORNERS || faces.len() * 3 + ind.len() > MAX_CORNERS {
                return Err(format!("more than {MAX_CORNERS} corners"));
            }
            let base = points.len() as u32;
            points.extend(pos.chunks_exact(3).map(|p| world.transform_point3(Vec3::new(p[0], p[1], p[2]))));
            all_n &= nor.is_some();
            all_t &= uv.is_some();
            for tri in ind.chunks_exact(3) {
                let t = if flip { [tri[0], tri[2], tri[1]] } else { [tri[0], tri[1], tri[2]] };
                faces.push(t.iter().map(|&i| base + i).collect());
                if let Some(n) = &nor {
                    normals.push(
                        t.iter()
                            .map(|&i| {
                                (nmat * Vec3::from_slice(&n[i as usize * 3..i as usize * 3 + 3])).normalize_or_zero()
                            })
                            .collect(),
                    );
                }
                if let Some(u) = &uv {
                    texcoords.push(
                        t.iter().map(|&i| Vec3::new(u[i as usize * 2], 1.0 - u[i as usize * 2 + 1], 0.0)).collect(),
                    );
                }
            }
        }
    }
    if faces.is_empty() {
        return Err("no triangle primitives in the default scene".into());
    }
    Ok(Polygons {
        points,
        faces,
        colors: Binding::None,
        normals: if all_n { Binding::PerCorner(normals) } else { Binding::None },
        texcoords: if all_t { Binding::PerCorner(texcoords) } else { Binding::None },
        ccw: true,
        crease_angle: std::f32::consts::PI,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GLB from a JSON value and a BIN body, padded as the spec asks.
    fn glb(json: &Value, bin: &[u8]) -> Vec<u8> {
        let mut j = serde_json::to_vec(json).unwrap();
        while j.len() % 4 != 0 {
            j.push(b' ');
        }
        let mut b = bin.to_vec();
        while b.len() % 4 != 0 {
            b.push(0);
        }
        let total = 12 + 8 + j.len() + 8 + b.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(j.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&j);
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&b);
        out
    }

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// One quad (two triangles) with normals and UVs, under a node that moves it +10 in x.
    fn quad(node: &Value) -> Vec<u8> {
        let pos = f32s(&[0., 0., 0., 1., 0., 0., 1., 0., -1., 0., 0., -1.]);
        let nor = f32s(&[0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 1., 0.]);
        let uv = f32s(&[0., 1., 1., 1., 1., 0., 0., 0.]);
        let ind: Vec<u8> = [0u16, 1, 2, 0, 2, 3].iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut bin = pos.clone();
        bin.extend(&nor);
        bin.extend(&uv);
        bin.extend(&ind);
        let json = serde_json::json!({
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [node.clone()],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3}]}],
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 48},
                {"buffer": 0, "byteOffset": 48, "byteLength": 48},
                {"buffer": 0, "byteOffset": 96, "byteLength": 32},
                {"buffer": 0, "byteOffset": 128, "byteLength": 12}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"}]
        });
        glb(&json, &bin)
    }

    #[test]
    fn reads_a_quad_with_its_node_transform() {
        let p = read(&quad(&serde_json::json!({"mesh": 0, "translation": [10, 0, 0]}))).unwrap();
        assert_eq!(p.faces, vec![vec![0, 1, 2], vec![0, 2, 3]]);
        assert_eq!(p.points[1], Vec3::new(11., 0., 0.));
        let Binding::PerCorner(t) = &p.texcoords else { panic!("texcoords") };
        assert_eq!(t[0][0], Vec3::new(0., 0., 0.)); // glTF v=1 (bottom of the image) is X3D t=0
        assert_eq!(t[0][2], Vec3::new(1., 1., 0.));
        let Binding::PerCorner(n) = &p.normals else { panic!("normals") };
        assert_eq!(n[1][1], Vec3::Y);
        p.validate().unwrap();
    }

    #[test]
    fn mirroring_node_keeps_the_winding_outward() {
        let p = read(&quad(&serde_json::json!({"mesh": 0, "scale": [-1, 1, 1]}))).unwrap();
        assert_eq!(p.faces[0], vec![0, 2, 1]);
        let Binding::PerCorner(n) = &p.normals else { panic!("normals") };
        assert!((n[0][0] - Vec3::Y).length() < 1e-6);
    }

    #[test]
    fn child_nodes_compose() {
        let mut g = quad(&serde_json::json!({"children": [1], "translation": [0, 5, 0]}));
        // add node 1 holding the mesh: rebuild with two nodes
        let (mut json, bin) = {
            let (j, b) = chunks(&g).unwrap();
            (j, b.to_vec())
        };
        json["nodes"] =
            serde_json::json!([{"children": [1], "translation": [0, 5, 0]}, {"mesh": 0, "translation": [1, 0, 0]}]);
        g = glb(&json, &bin);
        let p = read(&g).unwrap();
        assert_eq!(p.points[0], Vec3::new(1., 5., 0.));
    }

    /// Offsets from the file that would overflow the bounds arithmetic, and attributes shorter than POSITION,
    /// are refused with an error, not a panic or a wrapped bounds check.
    #[test]
    fn refuses_offsets_that_overflow_and_attributes_that_are_short() {
        let g = quad(&serde_json::json!({"mesh": 0}));
        let (json, bin) = {
            let (j, b) = chunks(&g).unwrap();
            (j, b.to_vec())
        };
        let near_max = u64::MAX - 8;
        for (path, value) in [
            (("bufferViews", 0, "byteOffset"), near_max),
            (("bufferViews", 0, "byteLength"), near_max),
            (("bufferViews", 0, "byteStride"), near_max / 2),
            (("accessors", 0, "byteOffset"), near_max),
            (("bufferViews", 3, "byteOffset"), near_max),
            (("accessors", 3, "byteOffset"), near_max),
        ] {
            let mut j = json.clone();
            j[path.0][path.1][path.2] = serde_json::json!(value);
            let err = read(&glb(&j, &bin)).unwrap_err();
            assert!(err.contains("runs past"), "{path:?}: {err}");
        }
        for (acc, name) in [(1, "NORMAL"), (2, "TEXCOORD_0")] {
            let mut j = json.clone();
            j["accessors"][acc]["count"] = serde_json::json!(2);
            let err = read(&glb(&j, &bin)).unwrap_err();
            assert!(err.contains(name) && err.contains("2 elements for 4 vertices"), "{err}");
        }
    }

    #[test]
    fn refuses_what_it_cannot_read() {
        assert!(read(b"nope").unwrap_err().contains("magic"));
        let mut g = quad(&serde_json::json!({"mesh": 0}));
        let (mut json, bin) = {
            let (j, b) = chunks(&g).unwrap();
            (j, b.to_vec())
        };
        json["accessors"][0]["count"] = serde_json::json!(400);
        g = glb(&json, &bin);
        assert!(read(&g).unwrap_err().contains("runs past"));
        json["accessors"][0]["count"] = serde_json::json!(4);
        json["extensionsRequired"] = serde_json::json!(["KHR_draco_mesh_compression"]);
        assert!(read(&glb(&json, &bin)).unwrap_err().contains("draco"));
        json["extensionsRequired"] = serde_json::json!([]);
        json["accessors"][3]["count"] = serde_json::json!(6);
        let mut bad = bin.clone();
        bad[128] = 9; // index 9 of 4 vertices
        assert!(read(&glb(&json, &bad)).unwrap_err().contains("out of range"));
    }
}
