//! DDS volume textures for ImageTexture3D (19775-1 33.4.2 names DDS beside NRRD and DICOM).
//!
//! Read: the classic header with `DDSD_DEPTH` (a 2D DDS is a volume one slice deep), uncompressed
//! pixels described by channel masks (8 to 32 bits: luminance, luminance + alpha, alpha, RGB, RGBA in
//! any channel order), and the DX10 header's `R8G8B8A8`, `B8G8R8A8`, `R8` and `R8G8` UNORM formats.
//! Only the first mip level is used. Block-compressed (DXT / BC) volumes are refused with a reason.
//!
//! DDS rows run top-down; [`Texture3D`] keeps `y = 0` at the bottom, so each slice is flipped.

use crate::texture3d::{MAX_VALUES, Texture3D};

const DDSD_DEPTH: u32 = 0x80_0000;
const DDPF_ALPHAPIXELS: u32 = 0x1;
const DDPF_ALPHA: u32 = 0x2;
const DDPF_FOURCC: u32 = 0x4;
const DDPF_RGB: u32 = 0x40;
const DDPF_LUMINANCE: u32 = 0x2_0000;

/// True when the bytes start like a DDS file.
pub fn is_dds(bytes: &[u8]) -> bool {
    bytes.starts_with(b"DDS ")
}

/// How one pixel's bytes become RGBA: little-endian pixels of `bytes` bytes, channels picked out by mask
/// (`0` = absent).
struct Layout {
    bytes: usize,
    r: u32,
    g: u32,
    b: u32,
    a: u32,
}

fn u32_at(b: &[u8], at: usize) -> Result<u32, String> {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| "DDS header is cut short".into())
}

/// A mask's value scaled to 0..255.
fn channel(px: u32, mask: u32) -> Option<u8> {
    if mask == 0 {
        return None;
    }
    let v = (px & mask) >> mask.trailing_zeros();
    let max = mask >> mask.trailing_zeros();
    Some(((u64::from(v) * 255 + u64::from(max) / 2) / u64::from(max)) as u8)
}

/// Read a DDS volume.
pub fn from_dds(bytes: &[u8]) -> Result<Texture3D, String> {
    if !is_dds(bytes) {
        return Err("not a DDS file".into());
    }
    let h = 4; // the header starts after the magic
    if u32_at(bytes, h)? != 124 {
        return Err("DDS header size is not 124".into());
    }
    let flags = u32_at(bytes, h + 4)?;
    let height = u32_at(bytes, h + 8)?;
    let width = u32_at(bytes, h + 12)?;
    let depth = if flags & DDSD_DEPTH != 0 { u32_at(bytes, h + 20)?.max(1) } else { 1 };
    let pf = h + 72;
    let pf_flags = u32_at(bytes, pf + 4)?;
    let four_cc = bytes.get(pf + 8..pf + 12).ok_or("DDS header is cut short")?;
    let bits = u32_at(bytes, pf + 12)?;
    let masks = [u32_at(bytes, pf + 16)?, u32_at(bytes, pf + 20)?, u32_at(bytes, pf + 24)?, u32_at(bytes, pf + 28)?];
    let mut data_at = 4 + 124;

    let (layout, components) = if pf_flags & DDPF_FOURCC != 0 {
        if four_cc != b"DX10" {
            return Err(format!(
                "DDS {} is block-compressed (only uncompressed volumes are read)",
                String::from_utf8_lossy(four_cc)
            ));
        }
        let dxgi = u32_at(bytes, data_at)?;
        let dimension = u32_at(bytes, data_at + 4)?;
        data_at += 20;
        if dimension != 4 && dimension != 3 {
            return Err(format!("DDS DX10 resource dimension {dimension} is not a 2D or 3D texture"));
        }
        match dxgi {
            // R8G8B8A8_UNORM (and _SRGB: the bytes are kept as they are, like 2D textures)
            28 | 29 => (Layout { bytes: 4, r: 0xff, g: 0xff00, b: 0xff_0000, a: 0xff00_0000 }, 4),
            // B8G8R8A8_UNORM (and _SRGB)
            87 | 91 => (Layout { bytes: 4, r: 0xff_0000, g: 0xff00, b: 0xff, a: 0xff00_0000 }, 4),
            // R8G8_UNORM: grey + alpha
            49 => (Layout { bytes: 2, r: 0xff, g: 0xff, b: 0xff, a: 0xff00 }, 2),
            // R8_UNORM: grey
            61 => (Layout { bytes: 1, r: 0xff, g: 0xff, b: 0xff, a: 0 }, 1),
            other => return Err(format!("DDS DXGI format {other} is not read (8-bit R, RG, RGBA or BGRA only)")),
        }
    } else {
        if !matches!(bits, 8 | 16 | 24 | 32) {
            return Err(format!("DDS with {bits}-bit pixels is not read"));
        }
        let bytes_pp = bits as usize / 8;
        let [r, g, b, a] = masks;
        let a = if pf_flags & (DDPF_ALPHAPIXELS | DDPF_ALPHA) != 0 { a } else { 0 };
        if pf_flags & DDPF_LUMINANCE != 0 {
            (Layout { bytes: bytes_pp, r, g: r, b: r, a }, if a != 0 { 2 } else { 1 })
        } else if pf_flags & DDPF_RGB != 0 {
            (Layout { bytes: bytes_pp, r, g, b, a }, if a != 0 { 4 } else { 3 })
        } else if pf_flags & DDPF_ALPHA != 0 {
            // Alpha only: white, with that alpha (as a 2D alpha texture shows).
            (Layout { bytes: bytes_pp, r: 0, g: 0, b: 0, a }, 2)
        } else {
            return Err("DDS pixel format is neither RGB, luminance nor alpha".into());
        }
    };
    let Layout { bytes: bpp, r, g, b, a } = layout;

    if width == 0 || height == 0 {
        return Err("DDS has no pixels".into());
    }
    let texels = u64::from(width) * u64::from(height) * u64::from(depth);
    if texels * components as u64 > MAX_VALUES as u64 {
        return Err(format!("{width}×{height}×{depth} texels is too many"));
    }
    let need = texels as usize * bpp;
    let payload = bytes.get(data_at..).unwrap_or(&[]);
    if payload.len() < need {
        return Err(format!(
            "DDS holds {} of the {need} bytes its {width}×{height}×{depth} pixels need",
            payload.len()
        ));
    }
    let (w, hgt) = (width as usize, height as usize);
    let mut data = vec![0u8; texels as usize * 4];
    for z in 0..depth as usize {
        for y in 0..hgt {
            // Top-down in the file, bottom-up in the texture.
            let src_row = (z * hgt + y) * w * bpp;
            let dst_row = (z * hgt + (hgt - 1 - y)) * w * 4;
            for x in 0..w {
                let s = &payload[src_row + x * bpp..src_row + (x + 1) * bpp];
                let mut px = [0u8; 4];
                px[..bpp].copy_from_slice(s);
                let px = u32::from_le_bytes(px);
                let grey_only = r == 0 && g == 0 && b == 0;
                let out = [
                    channel(px, r).unwrap_or(if grey_only { 255 } else { 0 }),
                    channel(px, g).unwrap_or(if grey_only { 255 } else { 0 }),
                    channel(px, b).unwrap_or(if grey_only { 255 } else { 0 }),
                    channel(px, a).unwrap_or(255),
                ];
                data[dst_row + x * 4..dst_row + x * 4 + 4].copy_from_slice(&out);
            }
        }
    }
    Ok(Texture3D {
        size: [width, height, depth],
        components: components as u8,
        data,
        repeat: [false; 3],
        nearest: false,
        label: String::new(),
    })
}

/// Write an uncompressed RGBA8 DDS volume (`data` as [`Texture3D::data`], bottom row first): for tests and
/// demo files.
pub fn to_dds(size: [u32; 3], data: &[u8]) -> Vec<u8> {
    let [w, h, d] = size;
    let mut out = Vec::with_capacity(128 + data.len());
    out.extend_from_slice(b"DDS ");
    let mut head = [0u32; 31];
    head[0] = 124;
    head[1] = 0x1 | 0x2 | 0x4 | 0x1000 | 0x8 | DDSD_DEPTH; // caps, height, width, pixel format, pitch, depth
    head[2] = h;
    head[3] = w;
    head[4] = w * 4;
    head[5] = d;
    head[18] = 32; // pixel format size
    head[19] = DDPF_RGB | DDPF_ALPHAPIXELS;
    head[21] = 32;
    head[22] = 0xff;
    head[23] = 0xff00;
    head[24] = 0xff_0000;
    head[25] = 0xff00_0000;
    head[26] = 0x1000 | 0x8; // DDSCAPS_TEXTURE | DDSCAPS_COMPLEX
    head[27] = 0x20_0000; // DDSCAPS2_VOLUME
    for v in head {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let (w, h) = (w as usize, h as usize);
    for z in 0..d as usize {
        for y in (0..h).rev() {
            let row = (z * h + y) * w * 4;
            out.extend_from_slice(&data[row..row + w * 4]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_keeps_bottom_row_first() {
        // 2×2×2: each texel's red is its index, green marks the bottom row.
        let mut data = Vec::new();
        for z in 0..2u8 {
            for y in 0..2u8 {
                for x in 0..2u8 {
                    data.extend_from_slice(&[x + 2 * y + 4 * z, if y == 0 { 200 } else { 0 }, z * 100, 255]);
                }
            }
        }
        let file = to_dds([2, 2, 2], &data);
        let t = from_dds(&file).unwrap();
        assert_eq!(t.size, [2, 2, 2]);
        assert_eq!(t.components, 4);
        assert_eq!(t.data, data);
    }

    #[test]
    fn luminance_and_refusals() {
        let mut file = to_dds([1, 1, 1], &[0, 0, 0, 0]);
        // Rewrite as 8-bit luminance, one texel of 128.
        let pf = 4 + 72;
        file[pf + 4..pf + 8].copy_from_slice(&DDPF_LUMINANCE.to_le_bytes());
        file[pf + 12..pf + 16].copy_from_slice(&8u32.to_le_bytes());
        file[pf + 16..pf + 20].copy_from_slice(&0xffu32.to_le_bytes());
        file.truncate(128);
        file.push(128);
        let t = from_dds(&file).unwrap();
        assert_eq!((t.components, &t.data[..]), (1, &[128, 128, 128, 255][..]));

        let mut dxt = file.clone();
        dxt[pf + 4..pf + 8].copy_from_slice(&DDPF_FOURCC.to_le_bytes());
        dxt[pf + 8..pf + 12].copy_from_slice(b"DXT1");
        assert!(from_dds(&dxt).unwrap_err().contains("block-compressed"));

        // A header asking for more than the bound is refused before anything is allocated.
        let mut huge = to_dds([1, 1, 1], &[0; 4]);
        huge[4 + 8..4 + 12].copy_from_slice(&60000u32.to_le_bytes());
        huge[4 + 12..4 + 16].copy_from_slice(&60000u32.to_le_bytes());
        assert!(from_dds(&huge).unwrap_err().contains("too many"));
        // And one whose pixels are missing says so.
        let short = to_dds([2, 2, 2], &[7; 32]);
        assert!(from_dds(&short[..short.len() - 1]).unwrap_err().contains("bytes"));
        assert!(from_dds(&short[..20]).is_err());
    }
}
