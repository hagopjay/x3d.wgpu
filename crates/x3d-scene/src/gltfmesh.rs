//! glTF 2.0 (`.glb`, or a `.gltf` that carries its buffers as `data:` urls) as mesh data for InlineGeometry: the
//! geometry of every triangle primitive in the default scene, with node transforms applied, merged into one
//! [`Polygons`].
//!
//! Kept: every attribute format of the specification and of KHR_mesh_quantization (float, and signed or unsigned
//! bytes and shorts, normalized or not), `byteStride`, sparse accessors, indices (u8/u16/u32, or none), triangle
//! lists, strips and fans, node `matrix` or translation/rotation/scale, EXT_mesh_gpu_instancing,
//! KHR_node_visibility, morph targets at their default weights, skins at the pose the nodes give, both texture
//! coordinate sets, KHR_texture_transform, and flat normals where a primitive has none. glTF is Y-up,
//! right-handed, metres, like X3D, so positions are used as they are; texture `v` is flipped (`t = 1 - v`)
//! because glTF's image origin is top-left and X3D's is bottom-left. A mirroring node transform flips the
//! winding back.
//!
//! [`shapes`] adds the materials: PhysicalMaterial or UnlitMaterial, the images, wrap modes, and the material
//! extensions this engine draws (ior, specular, clearcoat, sheen, emissive strength).
//!
//! Not kept: animations, cameras, lights, points and lines, Draco/meshopt compression (refused with a message)
//! and buffers or images in files of their own. A Shape has one set of texture coordinates, so a material whose
//! pictures are placed differently keeps those placed like its first one.
//!
//! Every accessor is checked against its buffer view and the buffer before it is read, and the merged corner
//! count against [`crate::meshfile::MAX_CORNERS`], so a header cannot ask for more than the file holds.

use std::borrow::Cow;
use std::collections::HashMap;

use glam::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use serde_json::Value;

use crate::geometry::{Binding, Polygons};
use crate::meshfile::MAX_CORNERS;

const MAGIC: &[u8; 4] = b"glTF";

/// Deeper than this is a cycle, or as good as one.
const MAX_DEPTH: usize = 64;

/// More nodes than this in the scene are refused (a node reached twice counts twice).
const MAX_VISITS: usize = 1 << 20;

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

fn list(v: &Value) -> impl Iterator<Item = &Value> {
    v.as_array().into_iter().flatten()
}

fn floats(v: &Value) -> Option<Vec<f32>> {
    v.as_array()?.iter().map(|x| x.as_f64().map(|f| f as f32)).collect()
}

/// `n` numbers, or nothing.
fn numbers<const N: usize>(v: &Value) -> Option<[f32; N]> {
    floats(v)?.try_into().ok()
}

fn local_matrix(node: &Value) -> Mat4 {
    if let Some(m) = numbers::<16>(&node["matrix"]) {
        return Mat4::from_cols_array(&m);
    }
    let t = numbers(&node["translation"]).map_or(Vec3::ZERO, Vec3::from_array);
    let r = numbers(&node["rotation"]).map_or(Quat::IDENTITY, |q| Quat::from_array(q).normalize());
    let s = numbers(&node["scale"]).map_or(Vec3::ONE, Vec3::from_array);
    Mat4::from_scale_rotation_translation(s, r, t)
}

/// How `m` carries normals: its cofactors, the inverse transpose without dividing by the determinant (so a
/// flattened part still has normals), with the determinant's sign so that a mirror keeps them outward.
fn normal_matrix(m: &Mat4) -> Mat3 {
    let m = Mat3::from_mat4(*m);
    let (a, b, c) = (m.x_axis, m.y_axis, m.z_axis);
    let cofactors = Mat3::from_cols(b.cross(c), c.cross(a), a.cross(b));
    if m.determinant() < 0.0 { cofactors * -1.0 } else { cofactors }
}

/// The bytes of a base64 `data:` url.
fn data_url(uri: &str) -> Option<Vec<u8>> {
    let (meta, payload) = uri.strip_prefix("data:")?.split_once(',')?;
    if !meta.ends_with(";base64") {
        return None;
    }
    crate::fields::base64_decode(payload)
}

/// Where a material's pictures lie on the surface: which TEXCOORD set, and KHR_texture_transform.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Placing {
    set: usize,
    offset: Vec2,
    rotation: f32,
    scale: Vec2,
}

impl Placing {
    const PLAIN: Placing = Placing { set: 0, offset: Vec2::ZERO, rotation: 0.0, scale: Vec2::ONE };

    fn of(info: &Value) -> Placing {
        let t = &info["extensions"]["KHR_texture_transform"];
        Placing {
            set: idx(t, "texCoord").or(idx(info, "texCoord")).unwrap_or(0),
            offset: numbers(&t["offset"]).map_or(Vec2::ZERO, Vec2::from_array),
            rotation: t["rotation"].as_f64().unwrap_or(0.0) as f32,
            scale: numbers(&t["scale"]).map_or(Vec2::ONE, Vec2::from_array),
        }
    }

    /// Translation × rotation × scale. The turn is counter-clockwise as seen on the image, whose `v` runs down
    /// (as the extension says in words, and as Khronos' viewer, three.js and Babylon.js do it).
    fn apply(&self, uv: Vec2) -> Vec2 {
        let (sin, cos) = self.rotation.sin_cos();
        let p = uv * self.scale;
        Vec2::new(cos * p.x + sin * p.y, cos * p.y - sin * p.x) + self.offset
    }
}

/// The pictures of a material, with the field of the X3D material each goes into.
fn pictures(mat: &Value) -> [(&'static str, &Value); 5] {
    let pbr = &mat["pbrMetallicRoughness"];
    [
        ("baseTexture", &pbr["baseColorTexture"]),
        ("metallicRoughnessTexture", &pbr["metallicRoughnessTexture"]),
        ("normalTexture", &mat["normalTexture"]),
        ("occlusionTexture", &mat["occlusionTexture"]),
        ("emissiveTexture", &mat["emissiveTexture"]),
    ]
}

/// The placing of a material's first picture; the Shape's texture coordinates follow it.
fn placing(mat: &Value) -> Option<Placing> {
    pictures(mat).iter().find(|(_, info)| idx(info, "index").is_some()).map(|(_, info)| Placing::of(info))
}

/// A glTF file with its buffers at hand.
struct File<'a> {
    gltf: Value,
    /// Every buffer's bytes; `None` for one in a file of its own.
    buffers: Vec<Option<Cow<'a, [u8]>>>,
}

/// A node of the scene, and where it is.
struct Placed {
    node: usize,
    world: Mat4,
}

/// One primitive's corners, in the mesh's own space.
struct Corners {
    points: Vec<Vec3>,
    normals: Option<Vec<Vec3>>,
    uvs: Option<Vec<Vec2>>,
    colors: Option<Vec<Vec4>>,
    triangles: Vec<[u32; 3]>,
}

impl<'a> File<'a> {
    fn open(bytes: &'a [u8]) -> Result<File<'a>, String> {
        let text = bytes.trim_ascii_start();
        let (gltf, bin) = if text.starts_with(b"{") {
            (serde_json::from_slice(text).map_err(|e| format!("glTF JSON: {e}"))?, None)
        } else {
            let (json, bin) = chunks(bytes)?;
            (json, Some(bin))
        };
        let buffers = list(&gltf["buffers"])
            .enumerate()
            .map(|(i, b)| match b["uri"].as_str() {
                Some(uri) => data_url(uri).map(Cow::Owned),
                None if i == 0 => bin.map(Cow::Borrowed),
                None => None,
            })
            .collect();
        Ok(File { gltf, buffers })
    }

    /// The bytes of a buffer view: checked, because offsets come from the file.
    fn view(&self, i: usize) -> Result<(&[u8], &Value), String> {
        let view = self.gltf["bufferViews"].get(i).ok_or(format!("bufferView {i} does not exist"))?;
        let b = idx(view, "buffer").unwrap_or(0);
        let buffer = self
            .buffers
            .get(b)
            .ok_or(format!("buffer {b} does not exist"))?
            .as_deref()
            .ok_or(format!("buffer {b} is in a file of its own, which is not read here"))?;
        let start = idx(view, "byteOffset").unwrap_or(0);
        let len = idx(view, "byteLength").ok_or("bufferView without byteLength")?;
        let bytes = start.checked_add(len).and_then(|end| buffer.get(start..end));
        Ok((bytes.ok_or(format!("bufferView {i} runs past its buffer"))?, view))
    }

    /// `count` rows of `width` numbers from a buffer view, `size` bytes each, turned into `T` by `number`.
    #[allow(clippy::too_many_arguments)]
    fn rows<T>(
        &self,
        view: usize,
        offset: usize,
        count: usize,
        width: usize,
        size: usize,
        number: impl Fn(&[u8]) -> T,
        what: &str,
    ) -> Result<Vec<T>, String> {
        let past = || format!("{what} runs past its bufferView or the BIN chunk");
        let (bytes, view) = self.view(view).map_err(|e| if e.contains("past") { past() } else { e })?;
        let row = size * width;
        let stride = idx(view, "byteStride").filter(|&s| s > 0).unwrap_or(row);
        let mut out = Vec::new();
        if count > 0 {
            let last = stride.checked_mul(count - 1).and_then(|r| r.checked_add(offset)?.checked_add(row));
            if last.is_none_or(|end| end > bytes.len()) {
                return Err(past());
            }
            out.reserve_exact(count * width);
            for i in 0..count {
                let at = offset + i * stride;
                out.extend(bytes[at..at + row].chunks_exact(size).map(&number));
            }
        }
        Ok(out)
    }

    /// One accessor as rows of `width` numbers, the sparse part applied.
    fn accessor<T: Clone + Default>(
        &self,
        i: usize,
        width: usize,
        number: impl Fn(u64, bool, &[u8]) -> T,
    ) -> Result<Vec<T>, String> {
        let a = self.gltf["accessors"].get(i).ok_or(format!("accessor {i} does not exist"))?;
        let count = idx(a, "count").ok_or("accessor without count")?;
        let comps = match a["type"].as_str() {
            Some("SCALAR") => 1,
            Some("VEC2") => 2,
            Some("VEC3") => 3,
            Some("VEC4") => 4,
            Some("MAT4") => 16,
            t => return Err(format!("accessor {i}: type {t:?} is not read here")),
        };
        if comps != width {
            return Err(format!("accessor {i}: {comps} components, {width} wanted"));
        }
        let kind = a["componentType"].as_u64().unwrap_or(0);
        let size = component_size(kind).ok_or(format!("accessor {i}: componentType {kind} is not read here"))?;
        if count.saturating_mul(width) > MAX_CORNERS * 4 {
            return Err(format!("accessor {i}: {count} elements is over the limit"));
        }
        let normalized = a["normalized"].as_bool().unwrap_or(false);
        let number = |b: &[u8]| number(kind, normalized, b);
        let what = format!("accessor {i}");
        let mut out = match idx(a, "bufferView") {
            Some(view) => self.rows(view, idx(a, "byteOffset").unwrap_or(0), count, width, size, number, &what)?,
            None => vec![T::default(); count * width], // all zeros, as the specification says
        };
        if let Some(sparse) = a.get("sparse") {
            let n = idx(sparse, "count").ok_or("sparse accessor without count")?;
            if n > count {
                return Err(format!("accessor {i}: {n} sparse values for {count} elements"));
            }
            let (at, values) = (&sparse["indices"], &sparse["values"]);
            let view = |v: &Value| idx(v, "bufferView").ok_or("sparse accessor without bufferView");
            let offset = |v: &Value| idx(v, "byteOffset").unwrap_or(0);
            let at_kind = at["componentType"].as_u64().unwrap_or(0);
            let at_size =
                component_size(at_kind).ok_or(format!("accessor {i}: sparse indices of componentType {at_kind}"))?;
            let places = self.rows(view(at)?, offset(at), n, 1, at_size, |b| whole(at_kind, b), &what)?;
            let values = self.rows(view(values)?, offset(values), n, width, size, number, &what)?;
            for (place, row) in places.iter().zip(values.chunks_exact(width)) {
                let k = *place as usize;
                if k >= count {
                    return Err(format!("accessor {i}: sparse index {k} is out of range (only {count} elements)"));
                }
                out[k * width..(k + 1) * width].clone_from_slice(row);
            }
        }
        Ok(out)
    }

    fn floats(&self, i: usize, width: usize) -> Result<Vec<f32>, String> {
        self.accessor(i, width, number)
    }

    fn vec3s(&self, i: usize) -> Result<Vec<Vec3>, String> {
        Ok(self.floats(i, 3)?.chunks_exact(3).map(Vec3::from_slice).collect())
    }

    fn indices(&self, i: usize, vertices: usize) -> Result<Vec<u32>, String> {
        let out = self.accessor(i, 1, |kind, _, b| whole(kind, b))?;
        if let Some(&bad) = out.iter().find(|&&k| k as usize >= vertices) {
            return Err(format!("index {bad} is out of range (only {vertices} vertices)"));
        }
        Ok(out)
    }

    /// The nodes of the scene that are shown, each with its place in it. A node that KHR_node_visibility hides
    /// hides what is under it, but goes on carrying a skin, so every node's place is in the map.
    fn placed(&self) -> Result<(Vec<Placed>, HashMap<usize, Mat4>), String> {
        let gltf = &self.gltf;
        let child = |v: &Value| v.as_u64().and_then(|n| usize::try_from(n).ok());
        let roots: Vec<usize> = match gltf["scenes"].get(idx(gltf, "scene").unwrap_or(0)) {
            Some(s) => list(&s["nodes"]).filter_map(child).collect(),
            None => (0..gltf["nodes"].as_array().map_or(0, Vec::len)).collect(),
        };
        let (mut shown, mut places) = (Vec::new(), HashMap::new());
        let mut stack: Vec<_> = roots.into_iter().rev().map(|n| (n, Mat4::IDENTITY, 0, true)).collect();
        let mut visits = 0;
        while let Some((node, parent, depth, visible)) = stack.pop() {
            visits += 1;
            if depth > MAX_DEPTH || visits > MAX_VISITS {
                return Err(format!("node hierarchy deeper than {MAX_DEPTH} (or a cycle)"));
            }
            let n = gltf["nodes"].get(node).ok_or(format!("node {node} does not exist"))?;
            let world = parent * local_matrix(n);
            let visible = visible && n["extensions"]["KHR_node_visibility"]["visible"].as_bool() != Some(false);
            places.insert(node, world);
            if visible {
                shown.push(Placed { node, world });
            }
            stack.extend(list(&n["children"]).filter_map(child).map(|c| (c, world, depth + 1, visible)));
        }
        Ok((shown, places))
    }

    /// Where the mesh of a node is drawn: once, or once per instance (EXT_mesh_gpu_instancing).
    fn instances(&self, node: &Value, world: Mat4) -> Result<Vec<Mat4>, String> {
        let attributes = &node["extensions"]["EXT_mesh_gpu_instancing"]["attributes"];
        let read = |name: &str, width| idx(attributes, name).map(|a| self.floats(a, width)).transpose();
        let (t, r, s) = (read("TRANSLATION", 3)?, read("ROTATION", 4)?, read("SCALE", 3)?);
        let lengths =
            [t.as_ref().map(|v| v.len() / 3), r.as_ref().map(|v| v.len() / 4), s.as_ref().map(|v| v.len() / 3)];
        let Some(count) = lengths.into_iter().flatten().min() else { return Ok(vec![world]) };
        let vec3 = |v: &Option<Vec<f32>>, i: usize, or| v.as_ref().map_or(or, |v| Vec3::from_slice(&v[i * 3..]));
        Ok((0..count)
            .map(|i| {
                let turn = r.as_ref().map_or(Quat::IDENTITY, |v| Quat::from_slice(&v[i * 4..]).normalize());
                world * Mat4::from_scale_rotation_translation(vec3(&s, i, Vec3::ONE), turn, vec3(&t, i, Vec3::ZERO))
            })
            .collect())
    }

    /// For each vertex of a skinned primitive, the blend of its joints' matrices. The node's own transform
    /// plays no part in it.
    fn skinning(
        &self,
        skin: usize,
        attributes: &Value,
        vertices: usize,
        places: &HashMap<usize, Mat4>,
    ) -> Result<Vec<Mat4>, String> {
        let skin = self.gltf["skins"].get(skin).ok_or(format!("skin {skin} does not exist"))?;
        let binds = idx(skin, "inverseBindMatrices").map(|a| self.floats(a, 16)).transpose()?;
        let mut joints = Vec::new();
        for (i, joint) in list(&skin["joints"]).enumerate() {
            let place = joint.as_u64().and_then(|n| places.get(&usize::try_from(n).ok()?));
            let place = place.ok_or(format!("joint {i} of the skin is not in the scene"))?;
            let bind = match &binds {
                Some(b) => Mat4::from_cols_slice(b.get(i * 16..i * 16 + 16).ok_or("a joint has no bind matrix")?),
                None => Mat4::IDENTITY,
            };
            joints.push(*place * bind);
        }
        let mut out = vec![Mat4::ZERO; vertices];
        for set in 0.. {
            let named = |name: &str| idx(attributes, &format!("{name}_{set}"));
            let (Some(j), Some(w)) = (named("JOINTS"), named("WEIGHTS")) else { break };
            let (j, w) = (self.accessor(j, 4, |kind, _, b| whole(kind, b))?, self.floats(w, 4)?);
            if j.len() != vertices * 4 || w.len() != vertices * 4 {
                return Err(format!("JOINTS_{set} or WEIGHTS_{set} is shorter than POSITION"));
            }
            for (k, (&joint, &weight)) in j.iter().zip(&w).enumerate() {
                if weight != 0.0 {
                    out[k / 4] += *joints.get(joint as usize).ok_or(format!("joint {joint} does not exist"))? * weight;
                }
            }
        }
        Ok(out)
    }

    /// A triangle primitive's corners with its morph targets applied, or `None` for points and lines.
    fn corners(&self, prim: &Value, weights: &[f32]) -> Result<Option<Corners>, String> {
        let mode = prim["mode"].as_u64().unwrap_or(4);
        if !(4..=6).contains(&mode) {
            return Ok(None);
        }
        let attrs = &prim["attributes"];
        let mut points = self.vec3s(idx(attrs, "POSITION").ok_or("primitive without POSITION")?)?;
        let n = points.len();
        // glTF: every attribute of a primitive has the same count. One that is shorter would be read past its
        // end by the vertex indices below.
        let same = |name: &str, len: usize| {
            if len == n { Ok(()) } else { Err(format!("{name} has {len} elements for {n} vertices")) }
        };
        let mut normals = idx(attrs, "NORMAL").map(|a| self.vec3s(a)).transpose()?;
        if let Some(v) = &normals {
            same("NORMAL", v.len())?;
        }
        let place =
            idx(prim, "material").and_then(|m| placing(self.gltf["materials"].get(m)?)).unwrap_or(Placing::PLAIN);
        let uv_name = format!("TEXCOORD_{}", place.set);
        let mut uvs: Option<Vec<Vec2>> = match idx(attrs, &uv_name) {
            Some(a) => Some(self.floats(a, 2)?.chunks_exact(2).map(Vec2::from_slice).collect()),
            None => None,
        };
        if let Some(v) = &uvs {
            same(&uv_name, v.len())?;
        }
        // COLOR_0: VEC3 or VEC4 vertex colours, which the Shape's material multiplies.
        let width = |a: usize| if self.gltf["accessors"][a]["type"].as_str() == Some("VEC4") { 4 } else { 3 };
        let colours = |a: usize, alpha: f32| -> Result<Vec<Vec4>, String> {
            let w = width(a);
            let row = |c: &[f32]| Vec4::new(c[0], c[1], c[2], if w == 4 { c[3] } else { alpha });
            Ok(self.floats(a, w)?.chunks_exact(w).map(row).collect())
        };
        let mut colors = idx(attrs, "COLOR_0").map(|a| colours(a, 1.0)).transpose()?;
        if let Some(v) = &colors {
            same("COLOR_0", v.len())?;
        }

        for (target, &w) in list(&prim["targets"]).zip(weights).filter(|(_, w)| **w != 0.0) {
            if let Some(a) = idx(target, "POSITION") {
                points.iter_mut().zip(self.vec3s(a)?).for_each(|(p, d)| *p += d * w);
            }
            if let (Some(a), Some(v)) = (idx(target, "NORMAL"), &mut normals) {
                v.iter_mut().zip(self.vec3s(a)?).for_each(|(p, d)| *p += d * w);
            }
            if let (Some(a), Some(v)) = (idx(target, &uv_name), &mut uvs) {
                v.iter_mut().zip(self.floats(a, 2)?.chunks_exact(2)).for_each(|(p, d)| *p += Vec2::from_slice(d) * w);
            }
            if let (Some(a), Some(v)) = (idx(target, "COLOR_0"), &mut colors) {
                v.iter_mut().zip(colours(a, 0.0)?).for_each(|(p, d)| *p = (*p + d * w).clamp(Vec4::ZERO, Vec4::ONE));
            }
        }
        if let Some(v) = &mut uvs {
            // The image's origin is top-left in glTF, bottom-left in X3D.
            v.iter_mut().for_each(|p| {
                let q = place.apply(*p);
                *p = Vec2::new(q.x, 1.0 - q.y);
            });
        }

        let order = match idx(prim, "indices") {
            Some(a) => self.indices(a, n)?,
            None => (0..n as u32).collect(),
        };
        let triangles = match mode {
            4 => order.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(),
            // Every other triangle of a strip turns the other way.
            5 => order
                .windows(3)
                .enumerate()
                .map(|(i, t)| if i % 2 == 0 { [t[0], t[1], t[2]] } else { [t[0], t[2], t[1]] })
                .collect(),
            _ => order.get(1..).unwrap_or(&[]).windows(2).map(|t| [t[0], t[1], order[0]]).collect(),
        };
        Ok(Some(Corners { points, normals, uvs, colors, triangles }))
    }
}

fn component_size(kind: u64) -> Option<usize> {
    match kind {
        5120 | 5121 => Some(1),
        5122 | 5123 => Some(2),
        5125 | 5126 => Some(4),
        _ => None,
    }
}

/// An attribute's number: a float, or an integer as it stands or scaled to 0..1 (signed: -1..1).
fn number(kind: u64, normalized: bool, b: &[u8]) -> f32 {
    let (value, most) = match kind {
        5120 => (f32::from(i8::from_le_bytes([b[0]])), 127.0),
        5121 => (f32::from(b[0]), 255.0),
        5122 => (f32::from(i16::from_le_bytes([b[0], b[1]])), 32767.0),
        5123 => (f32::from(u16::from_le_bytes([b[0], b[1]])), 65535.0),
        5125 => return u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
        _ => return f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
    };
    if normalized { (value / most).max(-1.0) } else { value }
}

/// An index or a joint number: unsigned, 1, 2 or 4 bytes. Anything else is no index at all.
fn whole(kind: u64, b: &[u8]) -> u32 {
    match kind {
        5121 => u32::from(b[0]),
        5123 => u32::from(u16::from_le_bytes([b[0], b[1]])),
        5125 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        _ => u32::MAX,
    }
}

/// Read a file's triangle geometry into one [`Polygons`] (per-corner normals, colours and texture coordinates
/// where the primitives have them).
pub fn read(glb: &[u8]) -> Result<Polygons, String> {
    read_part(glb, None)
}

/// [`read`], or with `Some(material)` only the primitives that use that material (`Some(None)`: those with
/// none). This is how each material of a file gets a Shape of its own (see [`shapes`]).
pub fn read_part(glb: &[u8], only: Option<Option<usize>>) -> Result<Polygons, String> {
    let file = File::open(glb)?;
    let gltf = &file.gltf;
    for ext in list(&gltf["extensionsRequired"]) {
        let e = ext.as_str().unwrap_or("?");
        if matches!(e, "KHR_draco_mesh_compression" | "EXT_meshopt_compression" | "KHR_meshopt_compression") {
            return Err(format!("{e} is required and not supported"));
        }
    }
    let (shown, places) = file.placed()?;
    let (mut points, mut faces) = (Vec::<Vec3>::new(), Vec::<Vec<u32>>::new());
    let (mut normals, mut texcoords) = (Vec::<Vec<Vec3>>::new(), Vec::<Vec<Vec3>>::new());
    let mut colors = Vec::<Vec<Vec4>>::new();
    let (mut any_n, mut any_t, mut any_c) = (false, false, false);
    for Placed { node, world } in shown {
        let node = &gltf["nodes"][node];
        let Some(mi) = idx(node, "mesh") else { continue };
        let mesh = gltf["meshes"].get(mi).ok_or(format!("mesh {mi} does not exist"))?;
        let weights = floats(&node["weights"]).or_else(|| floats(&mesh["weights"])).unwrap_or_default();
        let skin = idx(node, "skin");
        let spots = if skin.is_some() { vec![Mat4::IDENTITY] } else { file.instances(node, world)? };
        for prim in list(&mesh["primitives"]) {
            if only.is_some_and(|m| m != idx(prim, "material")) {
                continue;
            }
            let Some(c) = file.corners(prim, &weights)? else { continue };
            let nv = c.points.len();
            let more = spots.len().saturating_mul(nv.max(c.triangles.len() * 3));
            if more > MAX_CORNERS || points.len() + more > MAX_CORNERS || faces.len() * 3 + more > MAX_CORNERS {
                return Err(format!("more than {MAX_CORNERS} corners"));
            }
            let bones = match skin {
                Some(s) if attribute(prim, "JOINTS_0") && attribute(prim, "WEIGHTS_0") => {
                    Some(file.skinning(s, &prim["attributes"], nv, &places)?)
                }
                _ => None,
            };
            any_n |= c.normals.is_some();
            any_t |= c.uvs.is_some();
            any_c |= c.colors.is_some();
            for spot in &spots {
                let base = points.len() as u32;
                let (nmat, mirrored) = (normal_matrix(spot), Mat3::from_mat4(*spot).determinant() < 0.0);
                let at = |i: u32| bones.as_ref().map(|b| &b[i as usize]);
                points.extend(
                    c.points.iter().enumerate().map(|(i, &p)| at(i as u32).unwrap_or(spot).transform_point3(p)),
                );
                for t in &c.triangles {
                    let flip = at(t[0]).map_or(mirrored, |m| Mat3::from_mat4(*m).determinant() < 0.0);
                    let t = if flip { [t[0], t[2], t[1]] } else { *t };
                    let corner = t.map(|i| points[base as usize + i as usize]);
                    faces.push(t.iter().map(|&i| base + i).collect());
                    // No normals: flat ones, as the specification asks.
                    let flat = (corner[1] - corner[0]).cross(corner[2] - corner[0]).normalize_or_zero();
                    normals.push(match &c.normals {
                        Some(n) => t
                            .iter()
                            .map(|&i| (at(i).map_or(nmat, normal_matrix) * n[i as usize]).normalize_or_zero())
                            .collect(),
                        None => vec![flat; 3],
                    });
                    let uv = |i: u32| c.uvs.as_ref().map_or(Vec2::ZERO, |v| v[i as usize]).extend(0.0);
                    texcoords.push(t.iter().map(|&i| uv(i)).collect());
                    let color = |i: u32| c.colors.as_ref().map_or(Vec4::ONE, |v| v[i as usize]);
                    colors.push(t.iter().map(|&i| color(i)).collect());
                }
            }
        }
    }
    if faces.is_empty() {
        return Err("no triangle primitives in the default scene".into());
    }
    // An InlineGeometry whose file says nothing about normals or texture coordinates has X3D's own: smooth
    // or faceted by its `smooth` field, and mapped over its box. A Shape made of a file's material has glTF's.
    let part = only.is_some();
    Ok(Polygons {
        points,
        faces,
        colors: if any_c { Binding::PerCorner(colors) } else { Binding::None },
        normals: if any_n || part { Binding::PerCorner(normals) } else { Binding::None },
        texcoords: if any_t || part { Binding::PerCorner(texcoords) } else { Binding::None },
        ccw: true,
        crease_angle: std::f32::consts::PI,
    })
}

fn attribute(prim: &Value, name: &str) -> bool {
    idx(&prim["attributes"], name).is_some()
}

/// More materials than this and the file loads as one untextured Shape: each material re-reads the geometry.
const MAX_PARTS: usize = 256;

/// A glTF file as X3D Shapes, one per material, so that an `Inline`d model keeps its colours and images.
#[derive(Debug)]
pub struct Shapes {
    /// The Shapes, as XML for a `<Scene>`.
    pub xml: String,
    /// The embedded images the XML names, to be handed over under these names before it is parsed.
    pub images: Vec<(String, Vec<u8>)>,
}

/// Text for one string of an XML attribute in single quotes that holds an `MFString`.
fn quoted(s: &str) -> String {
    let s = s.replace('\\', "\\\\").replace('"', "\\\"");
    s.replace('&', "&amp;").replace('<', "&lt;").replace('\'', "&apos;")
}

/// `name` is what the file's bytes are handed over as; the Shapes' geometry and images are named after it.
pub fn shapes(name: &str, glb: &[u8]) -> Result<Shapes, String> {
    let file = File::open(glb)?;
    let gltf = &file.gltf;
    let mut used: Vec<Option<usize>> = Vec::new();
    for Placed { node, .. } in file.placed()?.0 {
        let Some(mesh) = idx(&gltf["nodes"][node], "mesh").and_then(|m| gltf["meshes"].get(m)) else { continue };
        for prim in list(&mesh["primitives"]) {
            let m = idx(prim, "material");
            let triangles = (4..=6).contains(&prim["mode"].as_u64().unwrap_or(4));
            if triangles && !used.contains(&m) && used.len() <= MAX_PARTS {
                used.push(m);
            }
        }
    }
    let mut out = Shapes { xml: String::new(), images: Vec::new() };
    let shape = |look: &str, part: &str, solid: bool| {
        format!("<Shape>{look}<InlineGeometry solid='{solid}' url='\"{}{part}\"'/></Shape>", quoted(name))
    };
    if used.is_empty() || used.len() > MAX_PARTS {
        out.xml = shape("<Appearance><Material diffuseColor='0.8 0.8 0.82'/></Appearance>", "", false);
        return Ok(out);
    }
    // Images may share or overlap ranges of a buffer; bound what a small file can make us copy.
    let mut budget = glb.len().saturating_mul(2);
    for m in used {
        let part = match m {
            Some(i) => format!("#part={i}"),
            None => "#part=none".to_owned(),
        };
        // No material is the default one: white, metallic and rough.
        let mat = m.and_then(|i| gltf["materials"].get(i)).unwrap_or(&Value::Null);
        let look = appearance(&file, mat, name, &mut out.images, &mut budget);
        out.xml.push_str(&shape(&look, &part, mat["doubleSided"].as_bool() != Some(true)));
    }
    Ok(out)
}

/// The material extensions the engine draws, as the metadata it reads them from (`khr_materials` in the
/// parser). One whose factor is multiplied by a picture is left out, because the picture would be.
fn extensions(mat: &Value) -> String {
    let mut out = String::new();
    for (ext, fields) in [
        ("KHR_materials_ior", &["ior"][..]),
        ("KHR_materials_specular", &["specularFactor", "specularColorFactor"]),
        ("KHR_materials_clearcoat", &["clearcoatFactor", "clearcoatRoughnessFactor"]),
        ("KHR_materials_sheen", &["sheenColorFactor", "sheenRoughnessFactor"]),
        ("KHR_materials_emissive_strength", &["emissiveStrength"]),
    ] {
        let Some(set) = mat["extensions"][ext].as_object() else { continue };
        if set.keys().any(|k| k.ends_with("Texture")) {
            continue;
        }
        out.push_str(&format!("<MetadataSet containerField='metadata' name='{ext}'>"));
        for field in fields {
            let v = &mat["extensions"][ext][field];
            let Some(v) = v.as_f64().map(|x| vec![x as f32]).or_else(|| floats(v)) else { continue };
            let v: Vec<String> = v.iter().map(f32::to_string).collect();
            out.push_str(&format!("<MetadataFloat containerField='value' name='{field}' value='{}'/>", v.join(" ")));
        }
        out.push_str("</MetadataSet>");
    }
    out
}

/// A glTF material as an X3D 4 `Appearance` with a `PhysicalMaterial` (glTF's own model), or an
/// `UnlitMaterial` for KHR_materials_unlit.
fn appearance(file: &File, mat: &Value, name: &str, images: &mut Vec<(String, Vec<u8>)>, budget: &mut usize) -> String {
    let gltf = &file.gltf;
    let unit = |v: f32, or: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { or };
    let factor = |v: &Value, or: f32| v.as_f64().map_or(or, |f| unit(f as f32, or));
    let pbr = &mat["pbrMetallicRoughness"];
    let base = numbers(&pbr["baseColorFactor"]).unwrap_or([1.0; 4]).map(|v| unit(v, 1.0));
    let glow = numbers(&mat["emissiveFactor"]).unwrap_or([0.0; 3]).map(|v| unit(v, 0.0));
    let unlit = !mat["extensions"]["KHR_materials_unlit"].is_null();
    let mode = match mat["alphaMode"].as_str() {
        Some("MASK") => "MASK",
        Some("BLEND") => "BLEND",
        _ => "OPAQUE",
    };
    let transparency = if mode == "OPAQUE" { 0.0 } else { 1.0 - base[3] };
    let place = placing(mat);
    let mut textures = String::new();
    for (field, info) in pictures(mat) {
        // An unlit surface shows its base picture as it is, and no other.
        let field = match (unlit, field) {
            (true, "baseTexture") => "emissiveTexture",
            (true, _) => continue,
            _ => field,
        };
        if Some(Placing::of(info)) != place {
            continue;
        }
        let Some(texture) = idx(info, "index").and_then(|i| gltf["textures"].get(i)) else { continue };
        let Some(image) = idx(texture, "source") else { continue };
        let url = format!("{name}#image={image}");
        if !images.iter().any(|(n, _)| *n == url) {
            let Some(bytes) = image_bytes(file, image).filter(|b| b.len() <= *budget) else { continue };
            *budget -= bytes.len();
            images.push((url.clone(), bytes.into_owned()));
        }
        let sampler = idx(texture, "sampler").and_then(|i| gltf["samplers"].get(i));
        let wrap = |field: &str| match sampler.and_then(|s| s[field].as_u64()) {
            Some(33071) => "CLAMP_TO_EDGE",
            Some(33648) => "MIRRORED_REPEAT",
            _ => "REPEAT",
        };
        let sharp = sampler.and_then(|s| s["magFilter"].as_u64()) == Some(9728);
        let filter = if sharp { "NEAREST_PIXEL" } else { "AVG_PIXEL" };
        textures.push_str(&format!(
            "<ImageTexture containerField='{field}' url='\"{}\"'><TextureProperties boundaryModeS='{}' \
             boundaryModeT='{}' magnificationFilter='{filter}'/></ImageTexture>",
            quoted(&url),
            wrap("wrapS"),
            wrap("wrapT"),
        ));
    }
    let look = format!("<Appearance alphaMode='{mode}' alphaCutoff='{}'>", factor(&mat["alphaCutoff"], 0.5));
    let rgb = |c: &[f32]| format!("{} {} {}", c[0], c[1], c[2]);
    if unlit {
        return format!(
            "{look}<UnlitMaterial emissiveColor='{}' transparency='{transparency}'>{textures}</UnlitMaterial></Appearance>",
            rgb(&base)
        );
    }
    let scale = mat["normalTexture"]["scale"].as_f64().map_or(1.0, |s| s as f32);
    format!(
        "{look}<PhysicalMaterial baseColor='{}' transparency='{transparency}' metallic='{}' roughness='{}' \
         emissiveColor='{}' normalScale='{scale}' occlusionStrength='{}'>{}{textures}</PhysicalMaterial></Appearance>",
        rgb(&base),
        factor(&pbr["metallicFactor"], 1.0),
        factor(&pbr["roughnessFactor"], 1.0),
        rgb(&glow),
        factor(&mat["occlusionTexture"]["strength"], 1.0),
        extensions(mat),
    )
}

/// The bytes of an image kept in a buffer or in a `data:` url (one in a file of its own is not read).
fn image_bytes<'f>(file: &'f File, image: usize) -> Option<Cow<'f, [u8]>> {
    let image = file.gltf["images"].get(image)?;
    match image["uri"].as_str() {
        Some(uri) => data_url(uri).map(Cow::Owned),
        None => file.view(idx(image, "bufferView")?).ok().map(|(bytes, _)| Cow::Borrowed(bytes)),
    }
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
    fn each_material_is_a_shape_with_its_images() {
        let (mut json, bin) = {
            let g = quad(&serde_json::json!({"mesh": 0}));
            let (j, b) = chunks(&g).unwrap();
            (j, b.to_vec())
        };
        let first = json["meshes"][0]["primitives"][0].clone();
        let mut second = first.clone();
        second["material"] = serde_json::json!(1);
        let mut textured = first;
        textured["material"] = serde_json::json!(0);
        json["meshes"][0]["primitives"] = serde_json::json!([textured, second]);
        json["materials"] = serde_json::json!([
            {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
            {"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}}]);
        json["textures"] = serde_json::json!([{"source": 0}]);
        json["images"] = serde_json::json!([{"bufferView": 3, "mimeType": "image/png"}]);
        let g = glb(&json, &bin);
        let s = shapes("a'b.glb", &g).unwrap();
        assert_eq!(s.xml.matches("<Shape>").count(), 2);
        assert!(s.xml.contains("a&apos;b.glb#part=0") && s.xml.contains("baseColor='1 0 0'"), "{}", s.xml);
        assert_eq!(s.images, vec![("a'b.glb#image=0".to_owned(), bin[128..140].to_vec())]);
        assert_eq!(read_part(&g, Some(Some(1))).unwrap().faces.len(), 2);
        assert_eq!(read(&g).unwrap().faces.len(), 4);

        // An image view outside the BIN chunk is left out, not read.
        json["images"][0]["bufferView"] = serde_json::json!(0);
        json["bufferViews"][0]["byteLength"] = serde_json::json!(u64::MAX);
        assert!(shapes("x", &glb(&json, &bin)).unwrap().images.is_empty());
    }

    #[test]
    fn reads_vertex_colours() {
        let pos = f32s(&[0., 0., 0., 1., 0., 0., 1., 0., -1., 0., 0., -1.]);
        let col = f32s(&[1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1.]);
        let ind: Vec<u8> = [0u16, 1, 2, 0, 2, 3].iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut bin = pos.clone();
        bin.extend(&col);
        bin.extend(&ind);
        let json = serde_json::json!({
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2}]}],
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 48},
                {"buffer": 0, "byteOffset": 48, "byteLength": 48},
                {"buffer": 0, "byteOffset": 96, "byteLength": 12}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}]
        });
        let p = read(&glb(&json, &bin)).unwrap();
        let Binding::PerCorner(c) = &p.colors else { panic!("colours") };
        assert_eq!(c[0][0], Vec4::new(1., 0., 0., 1.));
        assert_eq!(c[0][2], Vec4::new(0., 0., 1., 1.));
        assert_eq!(c[1][2], Vec4::new(1., 1., 1., 1.));
        assert!(matches!(p.normals, Binding::None));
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

    /// The quad with its JSON changed; `more` is added to its BIN chunk (which holds 140 bytes before it).
    fn changed(more: &[u8], change: impl FnOnce(&mut Value)) -> Vec<u8> {
        let g = quad(&serde_json::json!({"mesh": 0}));
        let (mut json, bin) = chunks(&g).unwrap();
        change(&mut json);
        glb(&json, &[bin, more].concat())
    }

    /// Adds a tightly packed accessor over `at..at + len` of the BIN chunk, and gives its number.
    fn added(json: &mut Value, at: usize, len: usize, kind: u64, count: usize, ty: &str) -> usize {
        let view = json["bufferViews"].as_array().unwrap().len();
        let list = json["bufferViews"].as_array_mut().unwrap();
        list.push(serde_json::json!({"buffer": 0, "byteOffset": at, "byteLength": len}));
        let accessor = json["accessors"].as_array().unwrap().len();
        let list = json["accessors"].as_array_mut().unwrap();
        list.push(serde_json::json!({"bufferView": view, "componentType": kind, "count": count, "type": ty}));
        accessor
    }

    /// Where the corners of every triangle are.
    fn corners(p: &Polygons) -> Vec<Vec<Vec3>> {
        p.faces.iter().map(|f| f.iter().map(|&i| p.points[i as usize]).collect()).collect()
    }

    #[test]
    fn strips_and_fans_are_the_same_triangles() {
        let list = read(&changed(&[], |_| ())).unwrap();
        let points = [Vec3::ZERO, Vec3::X, Vec3::new(1., 0., -1.), Vec3::new(0., 0., -1.)];
        for (mode, order, want) in
            [(5, [1u16, 2, 0, 3], [[1, 2, 0], [2, 3, 0]]), (6, [0, 1, 2, 3], [[1, 2, 0], [2, 3, 0]])]
        {
            let order: Vec<u8> = order.iter().flat_map(|x| x.to_le_bytes()).collect();
            let p = read(&changed(&order, |j| {
                let a = added(j, 140, 8, 5123, 4, "SCALAR");
                j["meshes"][0]["primitives"][0]["indices"] = serde_json::json!(a);
                j["meshes"][0]["primitives"][0]["mode"] = serde_json::json!(mode);
            }))
            .unwrap();
            assert_eq!(corners(&p), want.map(|t| t.map(|i| points[i]).to_vec()), "mode {mode}");
            // Every triangle faces the way it does in the list.
            for t in corners(&p).iter().chain(&corners(&list)) {
                assert!((t[1] - t[0]).cross(t[2] - t[0]).y > 0.0);
            }
        }
    }

    #[test]
    fn sparse_values_replace_the_points_they_name() {
        // Point 2 goes to (5, 6, 7): over the buffer view, over an interleaved one, and over nothing.
        let more = [2u16.to_le_bytes().to_vec(), vec![0, 0], f32s(&[5., 6., 7.])].concat();
        let sparse = |j: &mut Value| {
            let (at, to) = (added(j, 140, 2, 5123, 1, "SCALAR"), added(j, 144, 12, 5126, 1, "VEC3"));
            j["accessors"][0]["sparse"] = serde_json::json!({"count": 1,
                "indices": {"bufferView": j["accessors"][at]["bufferView"], "componentType": 5123},
                "values": {"bufferView": j["accessors"][to]["bufferView"]}});
        };
        let p = read(&changed(&more, sparse)).unwrap();
        assert_eq!(p.points, [Vec3::ZERO, Vec3::X, Vec3::new(5., 6., 7.), Vec3::new(0., 0., -1.)]);
        let p = read(&changed(&more, |j| {
            sparse(j);
            j["bufferViews"][0]["byteStride"] = serde_json::json!(24);
            j["bufferViews"][0]["byteLength"] = serde_json::json!(96);
        }))
        .unwrap();
        assert_eq!(p.points[..3], [Vec3::ZERO, Vec3::new(1., 0., -1.), Vec3::new(5., 6., 7.)]);
        let nothing = |j: &mut Value| {
            sparse(j);
            j["accessors"][0].as_object_mut().unwrap().remove("bufferView");
        };
        let p = read(&changed(&more, nothing)).unwrap();
        assert_eq!(p.points, [Vec3::ZERO, Vec3::ZERO, Vec3::new(5., 6., 7.), Vec3::ZERO]);

        let past = [9u16.to_le_bytes().to_vec(), vec![0; 14]].concat();
        assert!(read(&changed(&past, sparse)).unwrap_err().contains("sparse index 9 is out of range"));
        let many = |j: &mut Value| {
            sparse(j);
            j["accessors"][0]["sparse"]["count"] = serde_json::json!(5);
        };
        assert!(read(&changed(&more, many)).unwrap_err().contains("5 sparse values for 4 elements"));
    }

    #[test]
    fn whole_numbers_are_scaled_when_the_file_says_so() {
        let points: Vec<u8> =
            [0i16, 0, 0, 32767, 0, 0, 32767, 0, -32768, 0, 0, -32767].iter().flat_map(|x| x.to_le_bytes()).collect();
        for (normalized, one) in [(true, 1.0), (false, 32767.0)] {
            let p = read(&changed(&points, |j| {
                let a = added(j, 140, 24, 5122, 4, "VEC3");
                j["accessors"][a]["normalized"] = serde_json::json!(normalized);
                j["meshes"][0]["primitives"][0]["attributes"]["POSITION"] = serde_json::json!(a);
                j["extensionsRequired"] = serde_json::json!(["KHR_mesh_quantization"]);
            }))
            .unwrap();
            assert_eq!(p.points[1], Vec3::X * one);
            // -32768 of 32767 is no less than -1.
            assert_eq!(p.points[2].z, if normalized { -1.0 } else { -32768.0 });
        }
    }

    #[test]
    fn morph_targets_move_the_points_by_their_weights() {
        let up = f32s(&[0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 1., 0.]);
        let morph = |j: &mut Value| {
            let a = added(j, 140, 48, 5126, 4, "VEC3");
            j["meshes"][0]["primitives"][0]["targets"] = serde_json::json!([{"POSITION": a}]);
            j["meshes"][0]["weights"] = serde_json::json!([0.5]);
        };
        assert_eq!(read(&changed(&up, morph)).unwrap().points[1], Vec3::new(1., 0.5, 0.));
        // The node's weights go before the mesh's.
        let node = |j: &mut Value| {
            morph(j);
            j["nodes"][0]["weights"] = serde_json::json!([2]);
        };
        assert_eq!(read(&changed(&up, node)).unwrap().points[1], Vec3::new(1., 2., 0.));
    }

    #[test]
    fn a_skin_follows_its_joints_and_not_its_node() {
        // Points 0 and 1 hang on joint 0 (moved to x = 10), points 2 and 3 half on each (joint 1 at x = 20);
        // both joints were bound at x = 1.
        let joints: Vec<u8> = [[0u8, 0, 0, 0], [0; 4], [0, 1, 0, 0], [0, 1, 0, 0]].concat();
        let weights = f32s(&[1., 0., 0., 0., 1., 0., 0., 0., 0.5, 0.5, 0., 0., 0.5, 0.5, 0., 0.]);
        let bind = Mat4::from_translation(-Vec3::X).to_cols_array();
        let more = [joints, weights, f32s(&bind), f32s(&bind)].concat();
        let skin = |j: &mut Value| {
            let (a, w) = (added(j, 140, 16, 5121, 4, "VEC4"), added(j, 156, 64, 5126, 4, "VEC4"));
            let b = added(j, 220, 128, 5126, 2, "MAT4");
            let attributes = &mut j["meshes"][0]["primitives"][0]["attributes"];
            attributes["JOINTS_0"] = serde_json::json!(a);
            attributes["WEIGHTS_0"] = serde_json::json!(w);
            j["skins"] = serde_json::json!([{"joints": [1, 2], "inverseBindMatrices": b}]);
            j["nodes"] = serde_json::json!([{"mesh": 0, "skin": 0, "translation": [0, 99, 0]},
                {"translation": [10, 0, 0]}, {"translation": [20, 0, 0]}]);
            j["scenes"][0]["nodes"] = serde_json::json!([0, 1, 2]);
        };
        let p = read(&changed(&more, skin)).unwrap();
        assert_eq!(p.points[1], Vec3::new(10., 0., 0.));
        assert_eq!(p.points[2], Vec3::new(15., 0., -1.));
        let lost = |j: &mut Value| {
            skin(j);
            j["scenes"][0]["nodes"] = serde_json::json!([0, 1]);
        };
        assert!(read(&changed(&more, lost)).unwrap_err().contains("not in the scene"));
        let none = [vec![7; 16], more[16..].to_vec()].concat();
        assert!(read(&changed(&none, skin)).unwrap_err().contains("joint 7 does not exist"));
    }

    #[test]
    fn instances_and_hidden_nodes() {
        let places = f32s(&[0., 0., 0., 0., 3., 0.]);
        let instances = |j: &mut Value| {
            let a = added(j, 140, 24, 5126, 2, "VEC3");
            j["nodes"][0]["extensions"]["EXT_mesh_gpu_instancing"]["attributes"]["TRANSLATION"] = serde_json::json!(a);
            j["nodes"][0]["translation"] = serde_json::json!([1, 0, 0]);
        };
        let p = read(&changed(&places, instances)).unwrap();
        assert_eq!((p.faces.len(), p.points[0], p.points[4]), (4, Vec3::X, Vec3::new(1., 3., 0.)));
        let hidden = |j: &mut Value| {
            j["nodes"] = serde_json::json!([{"mesh": 0, "children": [1]}, {"mesh": 0, "translation": [0, 1, 0]}]);
            j["nodes"][1]["extensions"]["KHR_node_visibility"]["visible"] = serde_json::json!(false);
        };
        assert_eq!(read(&changed(&[], hidden)).unwrap().faces.len(), 2);
    }

    #[test]
    fn a_part_has_flat_normals_when_the_file_has_none() {
        let bare = changed(&[], |j| {
            j["meshes"][0]["primitives"][0]["attributes"] = serde_json::json!({"POSITION": 0});
        });
        let Binding::PerCorner(n) = read_part(&bare, Some(None)).unwrap().normals else { panic!("normals") };
        assert_eq!(n, vec![vec![Vec3::Y; 3]; 2]);
        // An InlineGeometry of the whole file leaves them to its `smooth` field.
        assert!(matches!(read(&bare).unwrap().normals, Binding::None));
    }

    #[test]
    fn pictures_are_placed_by_the_material() {
        let g = changed(&[], |j| {
            j["meshes"][0]["primitives"][0]["material"] = serde_json::json!(0);
            j["materials"] = serde_json::json!([{"doubleSided": true, "pbrMetallicRoughness": {"baseColorTexture":
                {"index": 0, "texCoord": 1, "extensions": {"KHR_texture_transform":
                    {"texCoord": 0, "offset": [0.5, 0], "rotation": std::f32::consts::FRAC_PI_2, "scale": [2, 1]}}}},
                "emissiveTexture": {"index": 0},
                "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 3}}}]);
            j["textures"] = serde_json::json!([{"source": 0, "sampler": 0}]);
            j["samplers"] = serde_json::json!([{"wrapS": 33648, "wrapT": 33071, "magFilter": 9728}]);
            j["images"] = serde_json::json!([{"uri": "data:image/png;base64,AQID"}]);
        });
        // Corner 1 has uv (1, 1): scaled (2, 1), turned counter-clockwise on the image (1, -2), moved (1.5, -2).
        let Binding::PerCorner(t) = read(&g).unwrap().texcoords else { panic!("texcoords") };
        assert!((t[0][1] - Vec3::new(1.5, 3.0, 0.0)).length() < 1e-5, "{:?}", t[0][1]);
        let s = shapes("a.glb", &g).unwrap();
        assert_eq!(s.images, [("a.glb#image=0".to_owned(), vec![1, 2, 3])]);
        for want in [
            "boundaryModeS='MIRRORED_REPEAT' boundaryModeT='CLAMP_TO_EDGE' magnificationFilter='NEAREST_PIXEL'",
            "name='emissiveStrength' value='3'",
            "solid='false'",
        ] {
            assert!(s.xml.contains(want), "{want} is not in {}", s.xml);
        }
        // The emissive picture is placed otherwise, and a Shape has one set of texture coordinates.
        assert!(!s.xml.contains("emissiveTexture"), "{}", s.xml);
    }

    #[test]
    fn reads_the_text_form_with_its_buffer_inside() {
        let g = quad(&serde_json::json!({"mesh": 0}));
        let (mut json, _) = chunks(&g).unwrap();
        json["buffers"][0]["uri"] = serde_json::json!("model.bin");
        let err = read(&serde_json::to_vec(&json).unwrap()).unwrap_err();
        assert!(err.contains("a file of its own"), "{err}");
        // Three zero points and an index list 0, 0, 0 (18 bytes with the padding).
        json["buffers"][0] = serde_json::json!({"byteLength": 48, "uri": format!("data:application/octet-stream;base64,{}", "A".repeat(64))});
        json["meshes"][0]["primitives"][0] = serde_json::json!({"attributes": {"POSITION": 0}});
        json["accessors"][0]["count"] = serde_json::json!(3);
        assert_eq!(read(&serde_json::to_vec(&json).unwrap()).unwrap().points, [Vec3::ZERO; 3]);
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
