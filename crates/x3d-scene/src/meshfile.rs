//! Mesh files for InlineGeometry (X3D 4.1, Networking component): STL (ASCII and binary), PLY (ASCII and
//! binary, either endianness), Wavefront OBJ and binary glTF (`.glb`, [`crate::gltfmesh`]), each read into [`Polygons`].
//!
//! What is kept: positions, faces (polygons; OBJ and PLY faces with more than three corners stay
//! polygons and are fanned by the tessellator), per-vertex normals and colours (PLY), and texture
//! coordinates (PLY `s t` / `u v` / `texture_u texture_v`, OBJ `vt`). OBJ materials (`mtllib`, `usemtl`),
//! groups and lines are ignored. STL has one normal per facet, which the loader recomputes anyway.
//!
//! Every count a file states is checked against the bytes that follow and against [`MAX_CORNERS`]
//! before anything is allocated, so a header cannot ask for gigabytes.

use glam::{Vec2, Vec3, Vec4};

use crate::geometry::{Binding, Polygons};

/// The most face corners (and points) one file may hold: 2^24, about 5.6 million triangles.
pub const MAX_CORNERS: usize = 1 << 24;

/// Which reader a file needs: by its first bytes, then by its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Stl,
    Ply,
    Obj,
    /// Binary glTF 2.0 (with the `gltf` feature; [`crate::gltfmesh`]).
    Glb,
}

impl Format {
    pub fn sniff(bytes: &[u8], name: &str) -> Option<Format> {
        let lower = name.to_ascii_lowercase();
        if bytes.starts_with(b"glTF")
            || lower.ends_with(".glb")
            || lower.ends_with(".gltf")
            || name.starts_with("data:model/gltf")
        {
            Some(Format::Glb)
        } else if bytes.starts_with(b"ply") {
            Some(Format::Ply)
        } else if lower.ends_with(".stl") || bytes.starts_with(b"solid") || name.starts_with("data:model/stl") {
            Some(Format::Stl)
        } else if lower.ends_with(".obj") || name.starts_with("data:model/obj") {
            Some(Format::Obj)
        } else if lower.ends_with(".ply") {
            Some(Format::Ply)
        } else {
            None
        }
    }
}

/// Read a mesh file.
pub fn read(bytes: &[u8], format: Format) -> Result<Polygons, String> {
    let polys = match format {
        Format::Stl => stl(bytes)?,
        Format::Ply => ply(bytes)?,
        Format::Obj => obj(bytes)?,
        #[cfg(feature = "gltf")]
        Format::Glb => crate::gltfmesh::read(bytes)?,
        #[cfg(not(feature = "gltf"))]
        Format::Glb => return Err("GLB needs the `gltf` feature".into()),
    };
    polys.validate().map_err(|e| e.to_string())?;
    if polys.faces.is_empty() {
        return Err("no faces".into());
    }
    Ok(polys)
}

fn polygons(points: Vec<Vec3>, faces: Vec<Vec<u32>>) -> Polygons {
    Polygons {
        points,
        faces,
        colors: Binding::None,
        normals: Binding::None,
        texcoords: Binding::None,
        ccw: true,
        crease_angle: std::f32::consts::PI,
    }
}

/// Per-point values as per-corner values (when every point has one).
fn per_corner<T: Copy>(values: &[T], faces: &[Vec<u32>]) -> Binding<T> {
    if values.is_empty() {
        return Binding::None;
    }
    Binding::PerCorner(faces.iter().map(|f| f.iter().map(|&i| values[i as usize]).collect()).collect())
}

// --- STL ---------------------------------------------------------------------

fn stl(bytes: &[u8]) -> Result<Polygons, String> {
    // Binary STL: 80-byte header, a u32 count, 50 bytes per triangle. Some binary files also start with
    // "solid", so the size decides.
    if bytes.len() >= 84 {
        let n = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if n.checked_mul(50).and_then(|b| b.checked_add(84)) == Some(bytes.len()) {
            if n * 3 > MAX_CORNERS {
                return Err(format!("{n} triangles is too many"));
            }
            let mut points = Vec::with_capacity(n * 3);
            for t in 0..n {
                let at = 84 + t * 50 + 12; // skip the facet normal
                for k in 0..3 {
                    let f = |i: usize| {
                        let o = at + k * 12 + i * 4;
                        f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
                    };
                    points.push(Vec3::new(f(0), f(1), f(2)));
                }
            }
            let faces = (0..n as u32).map(|t| vec![3 * t, 3 * t + 1, 3 * t + 2]).collect();
            return Ok(polygons(points, faces));
        }
    }
    let text = std::str::from_utf8(bytes).map_err(|_| "binary STL whose size does not match its triangle count")?;
    let mut points = Vec::new();
    let mut faces = Vec::new();
    let mut face = Vec::new();
    for line in text.lines() {
        let mut w = line.split_whitespace();
        match w.next() {
            Some("vertex") => {
                let v: Vec<f32> = w
                    .take(3)
                    .map(|x| x.parse().map_err(|_| format!("bad number in '{line}'")))
                    .collect::<Result<_, _>>()?;
                let [x, y, z] = <[f32; 3]>::try_from(v).map_err(|_| format!("vertex needs three numbers: '{line}'"))?;
                if points.len() >= MAX_CORNERS {
                    return Err("too many vertices".into());
                }
                face.push(points.len() as u32);
                points.push(Vec3::new(x, y, z));
            }
            Some("endfacet") => faces.push(std::mem::take(&mut face)),
            _ => {}
        }
    }
    Ok(polygons(points, faces))
}

// --- PLY ---------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Scalar {
    fn parse(s: &str) -> Option<Scalar> {
        Some(match s {
            "char" | "int8" => Scalar::I8,
            "uchar" | "uint8" => Scalar::U8,
            "short" | "int16" => Scalar::I16,
            "ushort" | "uint16" => Scalar::U16,
            "int" | "int32" => Scalar::I32,
            "uint" | "uint32" => Scalar::U32,
            "float" | "float32" => Scalar::F32,
            "double" | "float64" => Scalar::F64,
            _ => return None,
        })
    }
    fn size(self) -> usize {
        match self {
            Scalar::I8 | Scalar::U8 => 1,
            Scalar::I16 | Scalar::U16 => 2,
            Scalar::I32 | Scalar::U32 | Scalar::F32 => 4,
            Scalar::F64 => 8,
        }
    }
    /// Integer types scale colours from their own range to 0..1.
    fn unit(self) -> f64 {
        match self {
            Scalar::U8 | Scalar::I8 => 255.0,
            Scalar::U16 | Scalar::I16 => 65535.0,
            _ => 1.0,
        }
    }
}

#[derive(Debug, Clone)]
enum Property {
    One(String, Scalar),
    /// A list: the count's type, then the items' type.
    List(String, Scalar, Scalar),
}

#[derive(Debug, Clone)]
struct Element {
    name: String,
    count: usize,
    props: Vec<Property>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Encoding {
    Ascii,
    Little,
    Big,
}

/// Reads PLY values one at a time, from text or binary.
struct Values<'a> {
    enc: Encoding,
    bytes: &'a [u8],
    at: usize,
}

impl Values<'_> {
    fn next(&mut self, s: Scalar) -> Result<f64, String> {
        if self.enc == Encoding::Ascii {
            while self.at < self.bytes.len() && self.bytes[self.at].is_ascii_whitespace() {
                self.at += 1;
            }
            let start = self.at;
            while self.at < self.bytes.len() && !self.bytes[self.at].is_ascii_whitespace() {
                self.at += 1;
            }
            let word = std::str::from_utf8(&self.bytes[start..self.at]).unwrap_or("");
            return word.parse::<f64>().map_err(|_| format!("PLY: '{word}' is not a number"));
        }
        let n = s.size();
        let raw = self.bytes.get(self.at..self.at + n).ok_or("PLY data ends early")?;
        self.at += n;
        let mut b = [0u8; 8];
        b[..n].copy_from_slice(raw);
        if self.enc == Encoding::Big {
            b[..n].reverse();
        }
        Ok(match s {
            Scalar::I8 => f64::from(b[0] as i8),
            Scalar::U8 => f64::from(b[0]),
            Scalar::I16 => f64::from(i16::from_le_bytes([b[0], b[1]])),
            Scalar::U16 => f64::from(u16::from_le_bytes([b[0], b[1]])),
            Scalar::I32 => f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Scalar::U32 => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Scalar::F32 => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Scalar::F64 => f64::from_le_bytes(b),
        })
    }
}

fn ply(bytes: &[u8]) -> Result<Polygons, String> {
    let end = bytes.windows(10).position(|w| w == b"end_header").ok_or("PLY without end_header")?;
    let header = std::str::from_utf8(&bytes[..end]).map_err(|_| "PLY header is not text")?;
    // The header ends at the end of its line ("\n" or "\r\n"); a file cut off there has an empty body.
    let body = bytes[end + 10..].iter().position(|&b| b == b'\n').map_or(bytes.len(), |i| end + 10 + i + 1);
    let body_len = bytes.len() - body;

    let mut enc = None;
    let mut elements: Vec<Element> = Vec::new();
    for line in header.lines().skip(1) {
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.as_slice() {
            ["format", f, ..] => {
                enc = Some(match *f {
                    "ascii" => Encoding::Ascii,
                    "binary_little_endian" => Encoding::Little,
                    "binary_big_endian" => Encoding::Big,
                    other => return Err(format!("PLY format '{other}'")),
                });
            }
            ["element", name, count] => {
                let count: usize = count.parse().map_err(|_| format!("PLY element count '{count}'"))?;
                // Every value takes at least one byte (or one character), so a count past the bytes left is a lie.
                if count > body_len || count > MAX_CORNERS {
                    return Err(format!("PLY says {count} {name}s; the file cannot hold them"));
                }
                elements.push(Element { name: (*name).to_owned(), count, props: Vec::new() });
            }
            ["property", "list", c, t, name] => {
                let (c, t) = (Scalar::parse(c), Scalar::parse(t));
                let e = elements.last_mut().ok_or("PLY property before any element")?;
                e.props.push(Property::List((*name).to_owned(), c.ok_or("PLY list type")?, t.ok_or("PLY list type")?));
            }
            ["property", t, name] => {
                let e = elements.last_mut().ok_or("PLY property before any element")?;
                e.props.push(Property::One((*name).to_owned(), Scalar::parse(t).ok_or(format!("PLY type '{t}'"))?));
            }
            _ => {}
        }
    }
    let enc = enc.ok_or("PLY without a format line")?;
    let mut values = Values { enc, bytes: &bytes[body..], at: 0 };

    let mut points = Vec::new();
    let mut normals = Vec::new();
    let mut colors = Vec::new();
    let mut uvs = Vec::new();
    let mut faces: Vec<Vec<u32>> = Vec::new();
    let mut corners = 0usize;
    for e in &elements {
        for _ in 0..e.count {
            let mut row: Vec<(&str, f64, Scalar)> = Vec::with_capacity(e.props.len());
            let mut list: Option<Vec<u32>> = None;
            for p in &e.props {
                match p {
                    Property::One(name, s) => row.push((name, values.next(*s)?, *s)),
                    Property::List(name, c, t) => {
                        let n = values.next(*c)?;
                        if !(0.0..=1e6).contains(&n) {
                            return Err(format!("PLY list of {n}"));
                        }
                        let n = n as usize;
                        corners += n;
                        if corners > MAX_CORNERS {
                            return Err("PLY has too many face corners".into());
                        }
                        let mut items = Vec::with_capacity(n.min(64));
                        for _ in 0..n {
                            items.push(values.next(*t)?);
                        }
                        if e.name == "face" && matches!(name.as_str(), "vertex_indices" | "vertex_index") {
                            list = Some(items.into_iter().map(|i| i.max(0.0) as u32).collect());
                        }
                    }
                }
            }
            let get = |names: &[&str]| row.iter().find(|(n, ..)| names.contains(n)).map(|&(_, v, s)| (v, s));
            match e.name.as_str() {
                "vertex" => {
                    let (Some((x, _)), Some((y, _)), Some((z, _))) = (get(&["x"]), get(&["y"]), get(&["z"])) else {
                        return Err("PLY vertex without x, y and z".into());
                    };
                    points.push(Vec3::new(x as f32, y as f32, z as f32));
                    if let (Some((x, _)), Some((y, _)), Some((z, _))) = (get(&["nx"]), get(&["ny"]), get(&["nz"])) {
                        normals.push(Vec3::new(x as f32, y as f32, z as f32));
                    }
                    if let (Some((r, s)), Some((g, _)), Some((b, _))) =
                        (get(&["red", "r"]), get(&["green", "g"]), get(&["blue", "b"]))
                    {
                        let a = get(&["alpha", "a"]).map_or(1.0, |(a, s)| a / s.unit());
                        let u = s.unit();
                        colors.push(Vec4::new((r / u) as f32, (g / u) as f32, (b / u) as f32, a as f32));
                    }
                    if let (Some((s, _)), Some((t, _))) = (get(&["s", "u", "texture_u"]), get(&["t", "v", "texture_v"]))
                    {
                        uvs.push(Vec2::new(s as f32, t as f32));
                    }
                }
                "face" => faces.extend(list),
                _ => {}
            }
        }
    }
    let n = points.len();
    let complete = |len: usize| len == n;
    let mut polys = polygons(points, faces);
    polys.validate().map_err(|e| e.to_string())?;
    if complete(normals.len()) {
        polys.normals = per_corner(&normals, &polys.faces);
    }
    if complete(colors.len()) {
        polys.colors = per_corner(&colors, &polys.faces);
    }
    if complete(uvs.len()) {
        let uvw: Vec<Vec3> = uvs.iter().map(|t| t.extend(0.0)).collect();
        polys.texcoords = per_corner(&uvw, &polys.faces);
    }
    Ok(polys)
}

// --- OBJ ---------------------------------------------------------------------

/// An OBJ face corner: its position, texture coordinate and normal indices.
type Corner = (usize, Option<usize>, Option<usize>);

fn obj(bytes: &[u8]) -> Result<Polygons, String> {
    let text = String::from_utf8_lossy(bytes);
    let mut v = Vec::new();
    let mut vt = Vec::new();
    let mut vn = Vec::new();
    // Each corner: (position, texcoord, normal) indices, as given.
    let mut faces: Vec<Vec<Corner>> = Vec::new();
    let mut corners = 0usize;
    let nums = |w: std::str::SplitWhitespace<'_>, line: &str| -> Result<Vec<f32>, String> {
        w.map(|x| x.parse::<f32>().map_err(|_| format!("OBJ: bad number in '{line}'"))).collect()
    };
    for line in text.lines() {
        let mut w = line.split_whitespace();
        let Some(tag) = w.next() else { continue };
        match tag {
            "v" => {
                let n = nums(w, line)?;
                if n.len() < 3 {
                    return Err(format!("OBJ: '{line}' needs three numbers"));
                }
                v.push(Vec3::new(n[0], n[1], n[2]));
            }
            "vt" => {
                let n = nums(w, line)?;
                vt.push(Vec3::new(n.first().copied().unwrap_or(0.0), n.get(1).copied().unwrap_or(0.0), 0.0));
            }
            "vn" => {
                let n = nums(w, line)?;
                if n.len() < 3 {
                    return Err(format!("OBJ: '{line}' needs three numbers"));
                }
                vn.push(Vec3::new(n[0], n[1], n[2]));
            }
            "f" => {
                // A negative index counts back from the last one read so far.
                let resolve = |s: &str, len: usize| -> Result<Option<usize>, String> {
                    if s.is_empty() {
                        return Ok(None);
                    }
                    let i: i64 = s.parse().map_err(|_| format!("OBJ: bad index '{s}'"))?;
                    let i = if i < 0 { len as i64 + i } else { i - 1 };
                    if i < 0 || i as usize >= len {
                        return Err(format!("OBJ: index {s} is out of range ({len} values)"));
                    }
                    Ok(Some(i as usize))
                };
                let mut face = Vec::new();
                for c in w {
                    let mut parts = c.split('/');
                    let p =
                        resolve(parts.next().unwrap_or(""), v.len())?.ok_or("OBJ: face corner without a position")?;
                    let t = resolve(parts.next().unwrap_or(""), vt.len())?;
                    let n = resolve(parts.next().unwrap_or(""), vn.len())?;
                    face.push((p, t, n));
                }
                corners += face.len();
                if corners > MAX_CORNERS {
                    return Err("OBJ has too many face corners".into());
                }
                faces.push(face);
            }
            _ => {}
        }
    }
    let all_t = !faces.is_empty() && faces.iter().flatten().all(|c| c.1.is_some());
    let all_n = !faces.is_empty() && faces.iter().flatten().all(|c| c.2.is_some());
    let plain: Vec<Vec<u32>> = faces.iter().map(|f| f.iter().map(|c| c.0 as u32).collect()).collect();
    let mut polys = polygons(v, plain);
    if all_t {
        polys.texcoords =
            Binding::PerCorner(faces.iter().map(|f| f.iter().map(|c| vt[c.1.unwrap_or(0)]).collect()).collect());
    }
    if all_n {
        polys.normals =
            Binding::PerCorner(faces.iter().map(|f| f.iter().map(|c| vn[c.2.unwrap_or(0)]).collect()).collect());
    }
    Ok(polys)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Found by the `parse` fuzz target: a file that stops at `end_header` sliced one byte past its end.
    #[test]
    fn a_ply_that_ends_in_its_header_is_an_error() {
        for header in ["ply\nformat ascii 1.0\nend_header", "ply\nformat binary_little_endian 1.0\nend_headerxx"] {
            assert!(read(header.as_bytes(), Format::Ply).is_err(), "{header:?}");
        }
    }

    #[test]
    fn ascii_and_binary_stl() {
        let ascii = "solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid t\n";
        let p = read(ascii.as_bytes(), Format::Stl).unwrap();
        assert_eq!((p.points.len(), p.faces.len()), (3, 1));

        let mut bin = vec![0u8; 80];
        bin.extend_from_slice(&1u32.to_le_bytes());
        for f in [0.0f32, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0] {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        bin.extend_from_slice(&[0, 0]);
        let p = read(&bin, Format::Stl).unwrap();
        assert_eq!(p.points[1], Vec3::new(2.0, 0.0, 0.0));
        // A count that the bytes cannot hold is not believed (read as text, which fails).
        bin[80] = 200;
        assert!(read(&bin, Format::Stl).is_err());
    }

    #[test]
    fn ply_ascii_with_colours_and_a_quad() {
        let src = "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n\
                   property uchar red\nproperty uchar green\nproperty uchar blue\nelement face 1\n\
                   property list uchar int vertex_indices\nend_header\n\
                   0 0 0 255 0 0\n1 0 0 0 255 0\n1 1 0 0 0 255\n0 1 0 255 255 255\n4 0 1 2 3\n";
        let p = read(src.as_bytes(), Format::Ply).unwrap();
        assert_eq!(p.faces, vec![vec![0, 1, 2, 3]]);
        let Binding::PerCorner(c) = &p.colors else { panic!("colours") };
        assert_eq!(c[0][1], Vec4::new(0.0, 1.0, 0.0, 1.0));
    }

    #[test]
    fn ply_binary_big_endian_and_lies() {
        let mut b = b"ply\nformat binary_big_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar uint vertex_indices\nend_header\n".to_vec();
        for f in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            b.extend_from_slice(&f.to_be_bytes());
        }
        b.push(3);
        for i in [0u32, 1, 2] {
            b.extend_from_slice(&i.to_be_bytes());
        }
        let p = read(&b, Format::Ply).unwrap();
        assert_eq!(p.points[2], Vec3::Y);
        let lie = String::from_utf8_lossy(&b).replace("element vertex 3", "element vertex 999999999");
        assert!(read(lie.as_bytes(), Format::Ply).unwrap_err().contains("cannot hold"));
        assert!(read(&b[..b.len() - 2], Format::Ply).is_err());
    }

    #[test]
    fn obj_with_texcoords_normals_and_negative_indices() {
        let src = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n\
                   usemtl x\nf 1/1/1 2/2/1 3/3/1 4/4/1\nf -4/-4/-1 -2/-2/-1 -1/-1/-1\n";
        let p = read(src.as_bytes(), Format::Obj).unwrap();
        assert_eq!(p.faces, vec![vec![0, 1, 2, 3], vec![0, 2, 3]]);
        assert!(matches!(p.texcoords, Binding::PerCorner(_)) && matches!(p.normals, Binding::PerCorner(_)));
        assert!(read(b"v 0 0 0\nf 1 2 3\n", Format::Obj).unwrap_err().contains("out of range"));
    }

    #[test]
    fn sniffing() {
        assert_eq!(Format::sniff(b"ply\n", "x"), Some(Format::Ply));
        assert_eq!(Format::sniff(b"solid", "x"), Some(Format::Stl));
        assert_eq!(Format::sniff(b"\0\0", "a/b.STL"), Some(Format::Stl));
        assert_eq!(Format::sniff(b"v 0 0 0", "m.obj"), Some(Format::Obj));
        assert_eq!(Format::sniff(b"<X3D>", "m.x3d"), None);
    }
}
