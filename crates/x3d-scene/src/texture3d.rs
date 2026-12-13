//! X3D 3D textures (Texturing3D component): PixelTexture3D, ComposedTexture3D and ImageTexture3D,
//! decoded at load into one RGBA8 voxel grid each, kept once in [`crate::Scene::textures_3d`].
//! DEF/USE hands out the same index, so a volume and a shape that share a texture share its upload.
//!
//! Layout: texel `(x, y, z)` is at `4 * (x + w * (y + h * z))`, `x` along s, `y` along t, `z` along r,
//! and `y = 0` is t = 0 (the *bottom* row, as SFImage and NRRD keep it; picture files, top-down,
//! are flipped when stacked). Fewer than four components are spread as 2D textures are:
//! grey → `(L, L, L, 255)`, grey + alpha → `(L, L, L, A)`, RGB → `(R, G, B, 255)`. [`Texture3D::components`]
//! keeps the original count, which volume rendering needs (one component = an intensity that is also opacity).
//!
//! ImageTexture3D reads NRRD (`.nrrd`, or a `.nhdr` header with a detached data file): `raw`, `ascii`
//! and (feature `gzip`) `gzip` encodings, 8/16/32-bit integers and floats, either endianness, 3 axes or
//! 4 with the components first. Wider values are scaled from their own min..max into 0..255
//! (an approximation the loader reports). Uncompressed DDS volumes are read by [`crate::dds`]; DICOM is not.

use std::path::Path;

/// Most values (texels × components) a 3D texture may hold: 256³ grey, or about 203³ RGBA. Larger
/// volumes are refused rather than read (a file's header must not be able to ask for gigabytes).
pub const MAX_VALUES: usize = 1 << 25;

/// The node names this module handles.
pub const TEXTURE3D_NODES: &[&str] = &["PixelTexture3D", "ComposedTexture3D", "ImageTexture3D"];

/// One 3D texture, decoded.
#[derive(Debug, Clone, PartialEq)]
pub struct Texture3D {
    /// Width, height, depth in texels.
    pub size: [u32; 3],
    /// Components in the source: 1 grey, 2 grey + alpha, 3 RGB, 4 RGBA.
    pub components: u8,
    /// RGBA8, `size[0] * size[1] * size[2] * 4` bytes, x fastest (see the module notes).
    pub data: Vec<u8>,
    /// repeatS, repeatT, repeatR (TextureProperties' boundary modes, when given, win).
    pub repeat: [bool; 3],
    /// Sample the nearest texel: PixelTexture3D, or TextureProperties with NEAREST filters.
    pub nearest: bool,
    /// For logs: node name and DEF.
    pub label: String,
}

impl Texture3D {
    pub fn texels(&self) -> usize {
        self.size.iter().map(|&n| n as usize).product()
    }

    /// The RGBA texel at `(x, y, z)` (clamped into the grid).
    pub fn texel(&self, x: u32, y: u32, z: u32) -> [u8; 4] {
        let [w, h, d] = self.size;
        let (x, y, z) = (x.min(w - 1), y.min(h - 1), z.min(d - 1));
        let i = 4 * (x + w * (y + h * z)) as usize;
        [self.data[i], self.data[i + 1], self.data[i + 2], self.data[i + 3]]
    }
}

/// Spread one texel of `components` bytes into RGBA.
fn spread(components: u8, c: &[u8]) -> [u8; 4] {
    match components {
        1 => [c[0], c[0], c[0], 255],
        2 => [c[0], c[0], c[0], c[1]],
        3 => [c[0], c[1], c[2], 255],
        _ => [c[0], c[1], c[2], c[3]],
    }
}

/// `PixelTexture3D.image`: `components width height depth` then one integer per texel, the first
/// byte the highest (as SFImage), x fastest, then y (from the bottom), then z.
pub fn from_pixels(ints: &[i64]) -> Result<Texture3D, String> {
    let head: Vec<i64> = ints.iter().take(4).copied().collect();
    let [comps, w, h, d] = <[i64; 4]>::try_from(head).map_err(|_| "image is not 'components w h d texels…'")?;
    if !(1..=4).contains(&comps) || w <= 0 || h <= 0 || d <= 0 {
        return Err(format!("image header {comps} {w} {h} {d} is not 'components (1-4) width height depth'"));
    }
    let n = match w.checked_mul(h).and_then(|n| n.checked_mul(d)).and_then(|n| n.checked_mul(comps)) {
        Some(v) if v as u64 <= MAX_VALUES as u64 => (v / comps) as usize,
        _ => return Err(format!("{w}×{h}×{d} texels is too many")),
    };
    let px = &ints[4..];
    if px.len() < n {
        return Err(format!("image has {} of {n} texels", px.len()));
    }
    let comps = comps as u8;
    let mut data = Vec::with_capacity(n * 4);
    for &v in &px[..n] {
        let v = v as u32;
        let mut bytes = [0u8; 4];
        for (k, b) in bytes.iter_mut().take(comps as usize).enumerate() {
            *b = (v >> (8 * (comps as usize - 1 - k))) as u8;
        }
        data.extend_from_slice(&spread(comps, &bytes));
    }
    Ok(Texture3D {
        size: [w as u32, h as u32, d as u32],
        components: comps,
        data,
        repeat: [false; 3],
        nearest: true,
        label: String::new(),
    })
}

/// `ComposedTexture3D`: 2D pictures (top row first, as files keep them) stacked along r, the first at r = 0.
/// Every slice must have the first one's size; `components` is the most any slice seems to use.
pub fn from_slices(slices: &[image::RgbaImage]) -> Result<Texture3D, String> {
    let first = slices.first().ok_or("no 2D textures to stack")?;
    let (w, h) = first.dimensions();
    if let Some((i, s)) = slices.iter().enumerate().find(|(_, s)| s.dimensions() != (w, h)) {
        return Err(format!("slice {i} is {}×{}, slice 0 {w}×{h}", s.width(), s.height()));
    }
    let mut data = Vec::with_capacity((w * h) as usize * slices.len() * 4);
    let (mut grey, mut opaque) = (true, true);
    for s in slices {
        for y in (0..h).rev() {
            for x in 0..w {
                let p = s.get_pixel(x, y).0;
                grey &= p[0] == p[1] && p[1] == p[2];
                opaque &= p[3] == 255;
                data.extend_from_slice(&p);
            }
        }
    }
    let components = match (grey, opaque) {
        (true, true) => 1,
        (true, false) => 2,
        (false, true) => 3,
        (false, false) => 4,
    };
    Ok(Texture3D {
        size: [w, h, slices.len() as u32],
        components,
        data,
        repeat: [false; 3],
        nearest: false,
        label: String::new(),
    })
}

/// What [`from_nrrd`] read, besides the texture: whether values were rescaled into 8 bits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NrrdNotes {
    /// The values were wider than 8 bits and were scaled from (min, max).
    pub rescaled: Option<(f64, f64)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Kind {
    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "signed char" | "int8" | "int8_t" | "char" => Self::I8,
            "uchar" | "unsigned char" | "uint8" | "uint8_t" => Self::U8,
            "short" | "short int" | "signed short" | "signed short int" | "int16" | "int16_t" => Self::I16,
            "ushort" | "unsigned short" | "unsigned short int" | "uint16" | "uint16_t" => Self::U16,
            "int" | "signed int" | "int32" | "int32_t" => Self::I32,
            "uint" | "unsigned int" | "uint32" | "uint32_t" => Self::U32,
            "float" => Self::F32,
            "double" => Self::F64,
            _ => return None,
        })
    }

    fn bytes(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    fn value(self, b: &[u8], big: bool) -> f64 {
        let mut a = [0u8; 8];
        let n = self.bytes();
        a[..n].copy_from_slice(&b[..n]);
        if big {
            a[..n].reverse();
        }
        match self {
            Self::I8 => f64::from(a[0] as i8),
            Self::U8 => f64::from(a[0]),
            Self::I16 => f64::from(i16::from_le_bytes([a[0], a[1]])),
            Self::U16 => f64::from(u16::from_le_bytes([a[0], a[1]])),
            Self::I32 => f64::from(i32::from_le_bytes([a[0], a[1], a[2], a[3]])),
            Self::U32 => f64::from(u32::from_le_bytes([a[0], a[1], a[2], a[3]])),
            Self::F32 => f64::from(f32::from_le_bytes([a[0], a[1], a[2], a[3]])),
            Self::F64 => f64::from_le_bytes(a),
        }
    }
}

/// An NRRD file's bytes → a texture. `dir` finds a detached `data file` (none: only attached data).
pub fn from_nrrd(bytes: &[u8], dir: Option<&Path>) -> Result<(Texture3D, NrrdNotes), String> {
    if !bytes.starts_with(b"NRRD000") {
        return Err("not an NRRD file (no NRRD000 magic)".into());
    }
    // The header ends at the first empty line; the data follows it (unless detached).
    let mut at = 0;
    let mut fields = Vec::new();
    loop {
        let end = bytes[at..].iter().position(|&b| b == b'\n').map(|p| at + p);
        let line = &bytes[at..end.unwrap_or(bytes.len())];
        at = end.map_or(bytes.len(), |e| e + 1);
        let line = String::from_utf8_lossy(line).trim_end_matches('\r').to_owned();
        if line.is_empty() || end.is_none() {
            break;
        }
        if line.starts_with('#') || line.starts_with("NRRD") {
            continue;
        }
        if let Some((k, v)) = line.split_once(": ") {
            fields.push((k.trim().to_ascii_lowercase(), v.trim().to_owned()));
        }
        // `key:=value` lines are key/value pairs for other tools.
    }
    let field = |k: &str| fields.iter().find(|(f, _)| f == k).map(|(_, v)| v.as_str());
    let kind = field("type").ok_or("NRRD: no type")?;
    let kind = Kind::parse(kind).ok_or_else(|| format!("NRRD: type '{kind}' is not read"))?;
    let sizes: Vec<usize> = field("sizes")
        .ok_or("NRRD: no sizes")?
        .split_whitespace()
        .map(|s| s.parse().map_err(|_| format!("NRRD: size '{s}'")))
        .collect::<Result<_, _>>()?;
    let (comps, [w, h, d]) = match sizes[..] {
        [w, h, d] => (1, [w, h, d]),
        [c, w, h, d] if (1..=4).contains(&c) => (c, [w, h, d]),
        [w, h] => (1, [w, h, 1]),
        _ => return Err(format!("NRRD: sizes {sizes:?} (want 3 axes, or 4 with 1-4 components first)")),
    };
    let n = match comps.checked_mul(w).and_then(|n| n.checked_mul(h)).and_then(|n| n.checked_mul(d)) {
        Some(n) if n > 0 && n <= MAX_VALUES => n,
        _ => return Err(format!("NRRD: {w}×{h}×{d}×{comps} values (at most {MAX_VALUES})")),
    };
    let big = field("endian").is_some_and(|e| e == "big");
    let encoding = field("encoding").unwrap_or("raw");
    let detached;
    let payload: &[u8] = match field("data file").or_else(|| field("datafile")) {
        Some(name) => {
            let name = name.split_whitespace().next().unwrap_or(name);
            let dir = dir.ok_or("NRRD: a detached data file, and no folder to find it in")?;
            detached = std::fs::read(dir.join(name)).map_err(|e| format!("NRRD data file {name}: {e}"))?;
            &detached
        }
        None => &bytes[at..],
    };
    let skip = field("byte skip").and_then(|s| s.parse::<i64>().ok()).unwrap_or(0);
    let values: Vec<f64> = match encoding {
        "raw" => {
            let need = n * kind.bytes();
            let start = if skip < 0 { payload.len().saturating_sub(need) } else { skip as usize };
            let raw =
                payload.get(start..start.saturating_add(need)).ok_or("NRRD: the data is shorter than its sizes")?;
            raw.chunks_exact(kind.bytes()).map(|b| kind.value(b, big)).collect()
        }
        "gzip" | "gz" => gunzip_values(payload, n, kind, big)?,
        "ascii" | "text" | "txt" => {
            let v: Vec<f64> = String::from_utf8_lossy(payload)
                .split_ascii_whitespace()
                .take(n)
                .map(|t| t.parse::<f64>().map_err(|_| format!("NRRD: value '{t}'")))
                .collect::<Result<_, _>>()?;
            if v.len() < n {
                return Err(format!("NRRD: {} of {n} values", v.len()));
            }
            v
        }
        other => return Err(format!("NRRD: encoding '{other}' is not read")),
    };
    // 8-bit data goes in as it is; anything else is scaled from its own range.
    let (lo, hi) = values.iter().fold((f64::MAX, f64::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let rescale = !matches!(kind, Kind::U8);
    let to8 = |v: f64| -> u8 {
        if rescale { if hi > lo { ((v - lo) / (hi - lo) * 255.0).round() as u8 } else { 0 } } else { v as u8 }
    };
    let mut data = Vec::with_capacity(w * h * d * 4);
    let mut texel = [0u8; 4];
    for chunk in values.chunks_exact(comps) {
        for (t, &v) in texel.iter_mut().zip(chunk) {
            *t = to8(v);
        }
        data.extend_from_slice(&spread(comps as u8, &texel));
    }
    let tex = Texture3D {
        size: [w as u32, h as u32, d as u32],
        components: comps as u8,
        data,
        repeat: [false; 3],
        nearest: false,
        label: String::new(),
    };
    Ok((tex, NrrdNotes { rescaled: rescale.then_some((lo, hi)) }))
}

#[cfg(feature = "gzip")]
fn gunzip_values(payload: &[u8], n: usize, kind: Kind, big: bool) -> Result<Vec<f64>, String> {
    use std::io::Read;
    let mut raw = Vec::new();
    let need = n * kind.bytes();
    // Never inflate past what the header asks for (a small file can unpack to gigabytes).
    (flate2::read::GzDecoder::new(payload).take(need as u64))
        .read_to_end(&mut raw)
        .map_err(|e| format!("NRRD: gzip data: {e}"))?;
    let raw = raw.get(..need).ok_or("NRRD: the gzip data is shorter than its sizes")?;
    Ok(raw.chunks_exact(kind.bytes()).map(|b| kind.value(b, big)).collect())
}

#[cfg(not(feature = "gzip"))]
fn gunzip_values(_: &[u8], _: usize, _: Kind, _: bool) -> Result<Vec<f64>, String> {
    Err("NRRD: gzip encoding needs the `gzip` feature".into())
}

/// Write `tex`'s first component as an 8-bit NRRD (raw; gzip when `gzip` and the feature allow it).
/// The demo volumes under `scenes/volumes` are made with it.
pub fn to_nrrd(size: [u32; 3], values: &[u8], gzip: bool) -> Vec<u8> {
    let [w, h, d] = size;
    let encoding = if gzip && cfg!(feature = "gzip") { "gzip" } else { "raw" };
    let mut out = format!(
        "NRRD0004\n# x3d.wgpu\ntype: uchar\ndimension: 3\nsizes: {w} {h} {d}\nspacings: 1 1 1\nencoding: {encoding}\n\n"
    )
    .into_bytes();
    #[cfg(feature = "gzip")]
    if encoding == "gzip" {
        use std::io::Write;
        let mut z = flate2::write::GzEncoder::new(&mut out, flate2::Compression::best());
        let _ = z.write_all(values);
        let _ = z.finish();
        return out;
    }
    out.extend_from_slice(values);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixels_pack_like_sfimage() {
        // 2×1×2, two components: grey 0x80 alpha 0xff, then grey 0x10 alpha 0x20…
        let t = from_pixels(&[2, 2, 1, 2, 0x80ff, 0x1020, 0x00ff, 0xff00]).unwrap();
        assert_eq!(t.size, [2, 1, 2]);
        assert_eq!(t.components, 2);
        assert!(t.nearest);
        assert_eq!(t.texel(0, 0, 0), [0x80, 0x80, 0x80, 0xff]);
        assert_eq!(t.texel(1, 0, 0), [0x10, 0x10, 0x10, 0x20]);
        assert_eq!(t.texel(1, 0, 1), [0xff, 0xff, 0xff, 0x00]);
        assert!(from_pixels(&[1, 2, 2, 2, 0]).is_err());
        assert!(from_pixels(&[5, 1, 1, 1, 0]).is_err());
        // Headers that would overflow or ask for gigabytes are refused before anything is allocated.
        assert!(from_pixels(&[4, i64::MAX / 2, 3, 3, 0]).is_err());
        assert!(from_pixels(&[1, 4096, 4096, 4096, 0]).is_err());
        let f = b"NRRD0004\ntype: double\nsizes: 4 100000 100000 100000\nencoding: raw\n\n";
        assert!(from_nrrd(f, None).is_err());
    }

    #[test]
    fn slices_stack_bottom_up() {
        let mut a = image::RgbaImage::from_pixel(2, 2, image::Rgba([0, 0, 0, 255]));
        a.put_pixel(0, 0, image::Rgba([200, 200, 200, 255])); // top-left of the picture
        let b = image::RgbaImage::from_pixel(2, 2, image::Rgba([50, 50, 50, 255]));
        let t = from_slices(&[a, b]).unwrap();
        assert_eq!(t.size, [2, 2, 2]);
        assert_eq!(t.components, 1);
        assert_eq!(t.texel(0, 1, 0)[0], 200, "the picture's top row is t = 1");
        assert_eq!(t.texel(0, 0, 0)[0], 0);
        assert_eq!(t.texel(1, 1, 1)[0], 50);
        let odd = image::RgbaImage::new(3, 2);
        assert!(from_slices(&[image::RgbaImage::new(2, 2), odd]).is_err());
    }

    #[test]
    fn nrrd_raw_and_wide() {
        let vals: Vec<u8> = (0..24).map(|i| i * 10).collect();
        let (t, notes) = from_nrrd(&to_nrrd([2, 3, 4], &vals, false), None).unwrap();
        assert_eq!(t.size, [2, 3, 4]);
        assert_eq!(notes.rescaled, None);
        assert_eq!(t.texel(1, 2, 3), [230, 230, 230, 255]);
        // Big-endian 16-bit, scaled from its own range.
        let mut f = b"NRRD0004\ntype: ushort\ndimension: 3\nsizes: 2 1 1\nendian: big\nencoding: raw\n\n".to_vec();
        f.extend_from_slice(&[0x01, 0x00, 0x03, 0x00]);
        let (t, notes) = from_nrrd(&f, None).unwrap();
        assert_eq!(notes.rescaled, Some((256.0, 768.0)));
        assert_eq!((t.texel(0, 0, 0)[0], t.texel(1, 0, 0)[0]), (0, 255));
        // ASCII floats, four components.
        let f = b"NRRD0004\ntype: float\nsizes: 4 1 1 1\nencoding: ascii\n\n0 0.5 1 1\n";
        let (t, _) = from_nrrd(f, None).unwrap();
        assert_eq!(t.components, 4);
        assert_eq!(t.texel(0, 0, 0), [0, 128, 255, 255]);
        assert!(from_nrrd(b"P6\n", None).is_err());
    }

    #[cfg(feature = "gzip")]
    #[test]
    fn nrrd_gzip() {
        let vals: Vec<u8> = (0..64).collect();
        let bytes = to_nrrd([4, 4, 4], &vals, true);
        assert!(bytes.windows(13).any(|w| w == b"encoding: gzi"));
        let (t, _) = from_nrrd(&bytes, None).unwrap();
        assert_eq!(t.texel(3, 3, 3)[0], 63);
    }
}
