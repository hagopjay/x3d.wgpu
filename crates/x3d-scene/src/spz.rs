//! SPZ (Niantic's compressed Gaussian splats), versions 2 and 3: the gzip container.
//!
//! Layout, as `nianticlabs/spz` `load-spz.cc` writes it (checked byte for byte against that
//! library's own decoder for v2, see `work/spz-check`):
//! - header (16 B): magic `NGSP` (0x5053474E), version, point count, SH degree, fractional bits, flags, reserved;
//! - positions: N × 3 × 24-bit signed fixed point, little endian, `/ 2^fractionalBits`;
//! - alphas: N × u8, the opacity (after the sigmoid) × 255;
//! - colours: N × 3 × u8, `dc = (c / 255 − 0.5) / 0.15`;
//! - scales: N × 3 × u8, `ln s = c / 16 − 10`;
//! - rotations: v2 is N × 3 × u8 (x y z of the quaternion with w ≥ 0, `c / 127.5 − 1`); v3 is N × u32,
//!   "smallest three" (2 bits for the largest component's index, then three 10-bit signed magnitudes / √2);
//! - SH: N × K × 3 × u8, coefficient-major with the colour channel fastest, `(c − 128) / 128`.
//!
//! Version 4 (a zstd container) is not read here; files are checked and the reason given.
//! No coordinate conversion is applied, as libspz does with `CoordinateSystem::UNSPECIFIED`.
use std::io::Read;

/// A decoded SPZ cloud, in the arrays X3D's GaussianSplats uses.
#[derive(Debug, Clone, Default)]
pub struct Spz {
    pub positions: Vec<[f32; 3]>,
    /// Unit quaternions, x y z w.
    pub rotations: Vec<[f32; 4]>,
    /// Linear scales.
    pub scales: Vec<[f32; 3]>,
    /// Linear opacity 0..1.
    pub opacities: Vec<f32>,
    /// SH degree-0 coefficient per channel.
    pub dc: Vec<[f32; 3]>,
    /// SH degree 1..=3: per splat `K × 3` floats (K = 3, 8 or 15), coefficient-major, channel fastest.
    pub sh: Vec<f32>,
    pub sh_degree: u8,
    pub version: u32,
    pub antialiased: bool,
}

const MAGIC: u32 = 0x5053_474E;

thread_local! {
    static VIRTUAL: std::cell::RefCell<std::collections::HashMap<String, std::sync::Arc<Vec<u8>>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Make `bytes` loadable as `GaussianSplats url='"name"'` where there is no folder to read from
/// (the browser build: the page fetches the file and hands it over before parsing the X3D).
pub fn provide(name: &str, bytes: Vec<u8>) {
    // Also answer to the `./` form (and its absence): pages hand files over as `assets/x.glb`
    // while scenes name them `./assets/x.glb`, or the other way round.
    let mut keys = vec![name.to_owned()];
    if let Some(s) = name.strip_prefix("./") {
        keys.push(s.to_owned());
    } else if !name.starts_with('/') && !name.starts_with("data:") {
        keys.push(format!("./{name}"));
    }
    let bytes = std::sync::Arc::new(bytes);
    VIRTUAL.with(|v| {
        let mut v = v.borrow_mut();
        for k in keys {
            v.insert(k, std::sync::Arc::clone(&bytes));
        }
    });
}

/// A file given to [`provide`], if any.
pub fn provided(name: &str) -> Option<std::sync::Arc<Vec<u8>>> {
    VIRTUAL.with(|v| v.borrow().get(name).cloned())
}

pub fn sh_count(degree: u8) -> usize {
    match degree {
        0 => 0,
        1 => 3,
        2 => 8,
        _ => 15,
    }
}

pub fn decode(file: &[u8]) -> Result<Spz, String> {
    if file.len() >= 4 && u32::from_le_bytes([file[0], file[1], file[2], file[3]]) == MAGIC {
        return Err("SPZ version 4 (zstd container) is not supported yet; re-save as version 2 or 3".into());
    }
    let mut raw = Vec::new();
    flate2::read::GzDecoder::new(file).read_to_end(&mut raw).map_err(|e| format!("SPZ: not gzip ({e})"))?;
    let u32_at = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
    if raw.len() < 16 || u32_at(0) != MAGIC {
        return Err("SPZ: bad magic".into());
    }
    let version = u32_at(4);
    if !(1..=3).contains(&version) {
        return Err(format!("SPZ: version {version} not supported (2 and 3 are)"));
    }
    let n = u32_at(8) as usize;
    let (degree, frac, flags) = (raw[12], raw[13], raw[14]);
    if degree > 3 {
        return Err(format!("SPZ: SH degree {degree} not supported (0-3)"));
    }
    let k = sh_count(degree);
    let rot_bytes = if version >= 3 { 4 } else { 3 };
    let need = 16 + n * (9 + 1 + 3 + 3 + rot_bytes + k * 3);
    if raw.len() < need {
        return Err(format!("SPZ: {} bytes, need {need} for {n} points", raw.len()));
    }
    let mut o = 16;
    let pos = &raw[o..o + 9 * n];
    o += 9 * n;
    let alpha = &raw[o..o + n];
    o += n;
    let col = &raw[o..o + 3 * n];
    o += 3 * n;
    let scl = &raw[o..o + 3 * n];
    o += 3 * n;
    let rot = &raw[o..o + rot_bytes * n];
    o += rot_bytes * n;
    let sh = &raw[o..o + 3 * k * n];
    let step = 1.0 / (1u32 << frac) as f32;
    let fixed = |b: &[u8]| {
        let v = i32::from(b[0]) | (i32::from(b[1]) << 8) | (i32::from(b[2]) << 16);
        ((v << 8) >> 8) as f32 * step // sign-extend 24 bits
    };
    let mut out = Spz {
        sh_degree: degree,
        version,
        antialiased: flags & 1 == 1,
        sh: sh.iter().map(|&c| (f32::from(c) - 128.0) / 128.0).collect(),
        ..Default::default()
    };
    out.positions.reserve(n);
    out.rotations.reserve(n);
    for i in 0..n {
        let p = &pos[9 * i..9 * i + 9];
        out.positions.push([fixed(&p[0..3]), fixed(&p[3..6]), fixed(&p[6..9])]);
        out.opacities.push(f32::from(alpha[i]) / 255.0);
        let c = &col[3 * i..3 * i + 3];
        out.dc.push([0, 1, 2].map(|j| (f32::from(c[j]) / 255.0 - 0.5) / 0.15));
        let s = &scl[3 * i..3 * i + 3];
        out.scales.push([0, 1, 2].map(|j| (f32::from(s[j]) / 16.0 - 10.0).exp()));
        out.rotations.push(if version >= 3 {
            smallest_three(&rot[4 * i..4 * i + 4])
        } else {
            let r = &rot[3 * i..3 * i + 3];
            let [x, y, z] = [0, 1, 2].map(|j| f32::from(r[j]) / 127.5 - 1.0);
            [x, y, z, (1.0 - x * x - y * y - z * z).max(0.0).sqrt()]
        });
    }
    Ok(out)
}

fn smallest_three(r: &[u8]) -> [f32; 4] {
    let mut comp = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
    let mask = (1u32 << 9) - 1;
    let largest = (comp >> 30) as usize;
    let mut q = [0.0f32; 4];
    let mut sum = 0.0;
    for i in (0..4).rev() {
        if i != largest {
            let mag = comp & mask;
            let neg = (comp >> 9) & 1;
            comp >>= 10;
            let v = std::f32::consts::FRAC_1_SQRT_2 * mag as f32 / mask as f32;
            q[i] = if neg == 1 { -v } else { v };
            sum += q[i] * q[i];
        }
    }
    q[largest] = (1.0 - sum).max(0.0).sqrt();
    q
}
