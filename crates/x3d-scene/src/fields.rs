//! X3D *field* values: the text inside attributes like `size='2 2 2'`.
//!
//! X3D (XML encoding) stores every value as a string. Single-value fields
//! are `SF…` (SFVec3f = one 3-vector) and multi-value fields are `MF…`
//! (MFVec3f = a list of 3-vectors). Numbers are separated by whitespace
//! and/or commas, so `"0 0 0, 1 0 0"` and `"0,0,0 1,0,0"` are both fine.
//!
//! 🦀 **Rust idioms in this file**
//! - A trait ([`FieldValue`]) so one generic function can parse *any*
//!   field type: `node.field::<Vec3>("size")`.
//! - Const generics (`[f32; N]`) so the same code parses 2-, 3- and
//!   4-vectors without copy-paste.
//! - Iterators that borrow the input (`impl Iterator + '_`): no
//!   allocation until we `collect()`.
//! - `thiserror` for a typed error enum that still prints nicely.

use glam::{Quat, Vec2, Vec3, Vec4};

/// Why a field's text could not be parsed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum FieldError {
    #[error("`{0}` is not a number")]
    BadNumber(String),
    #[error("`{0}` is not a boolean (expected true/false)")]
    BadBool(String),
    #[error("expected {expected} numbers, found {found}")]
    WrongCount { expected: usize, found: usize },
    #[error("{found} numbers is not a multiple of {group}")]
    NotAMultiple { group: usize, found: usize },
}

/// Split a field string into number tokens.
///
/// ```
/// use x3d_scene::fields::tokens;
/// let t: Vec<&str> = tokens("1, 2  3,4").collect();
/// assert_eq!(t, ["1", "2", "3", "4"]);
/// ```
pub fn tokens(s: &str) -> impl Iterator<Item = &str> + '_ {
    // 🦀 `split` takes any `Pattern`; a closure works. `filter` drops the
    // empty strings produced by ", " (comma followed by a space).
    s.split(|c: char| c.is_ascii_whitespace() || c == ',').filter(|t| !t.is_empty())
}

/// One SFFloat token. Rust's `parse` also takes `NaN`, `inf` and `infinity`, and rounds
/// `1e39` to infinity; none of those is an X3D number (19776-1 5.3.4: "IEEE single-precision
/// floating point", written in decimal), and one NaN in a translation poisons every world
/// matrix and bounding box below it, so they are refused here, where every field is read.
pub fn float(t: &str) -> Result<f32, FieldError> {
    t.parse::<f32>().ok().filter(|x| x.is_finite()).ok_or_else(|| FieldError::BadNumber(t.to_owned()))
}

/// One SFDouble / SFTime token, finite as [`float`] is.
pub fn double(t: &str) -> Result<f64, FieldError> {
    t.parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(|| FieldError::BadNumber(t.to_owned()))
}

/// One SFInt32 token: decimal, or hexadecimal with `0x` / `0X` (19776-1 5.3.6, as SFImage
/// pixels are usually written). A hex value above `0x7FFFFFFF` keeps its 32 bits, as in C:
/// `0xFFFFFFFF` is −1.
pub fn int(t: &str) -> Result<i32, FieldError> {
    let bad = || FieldError::BadNumber(t.to_owned());
    let (neg, body) = match t.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    match body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        Some(hex) if !hex.starts_with(['+', '-']) => {
            let v = u32::from_str_radix(hex, 16).map_err(|_| bad())? as i32;
            Ok(if neg { v.wrapping_neg() } else { v })
        }
        Some(_) => Err(bad()),
        None => t.parse::<i32>().map_err(|_| bad()),
    }
}

/// Parse every token as `f32`.
pub fn floats(s: &str) -> impl Iterator<Item = Result<f32, FieldError>> + '_ {
    tokens(s).map(float)
}

/// Parse every token as `i32` (for index lists like `coordIndex`).
pub fn ints(s: &str) -> Result<Vec<i32>, FieldError> {
    // 🦀 Collecting an iterator of `Result<T, E>` into `Result<Vec<T>, E>`
    // stops at the first error. One of the most useful tricks in Rust.
    tokens(s).map(int).collect()
}

/// Exactly `N` floats, e.g. an SFVec3f.
///
/// ```
/// use x3d_scene::fields::fixed;
/// assert_eq!(fixed::<3>("1 2 3").unwrap(), [1.0, 2.0, 3.0]);
/// assert!(fixed::<3>("1 2").is_err());
/// ```
pub fn fixed<const N: usize>(s: &str) -> Result<[f32; N], FieldError> {
    let v: Vec<f32> = floats(s).collect::<Result<_, _>>()?;
    // 🦀 `TryFrom<Vec<T>> for [T; N]` gives the array back if the length is
    // right, or the Vec back (in `Err`) if it isn't.
    <[f32; N]>::try_from(v).map_err(|v| FieldError::WrongCount { expected: N, found: v.len() })
}

/// Groups of `N` floats, e.g. an MFVec3f. A trailing partial group is an error.
///
/// ```
/// use x3d_scene::fields::grouped;
/// let pts = grouped::<3>("0 0 0, 1 0 0").unwrap();
/// assert_eq!(pts.len(), 2);
/// ```
pub fn grouped<const N: usize>(s: &str) -> Result<Vec<[f32; N]>, FieldError> {
    let v: Vec<f32> = floats(s).collect::<Result<_, _>>()?;
    let chunks = v.chunks_exact(N);
    if !chunks.remainder().is_empty() {
        return Err(FieldError::NotAMultiple { group: N, found: v.len() });
    }
    // `chunk` is `&[f32]` with len N, so `try_into` cannot fail here.
    Ok(chunks.map(|chunk| chunk.try_into().expect("chunks_exact")).collect())
}

/// A type that can be parsed from an X3D attribute string.
///
/// Implement this for a new type and every `field::<YourType>()` call
/// works automatically. That is the power of traits + generics.
pub trait FieldValue: Sized {
    fn parse_field(s: &str) -> Result<Self, FieldError>;
    /// The value of an SFFloat or MFFloat field that holds angles, written in a file whose
    /// `UNIT category='angle'` multiplies by `k` to reach radians. Other types are unchanged
    /// (SFRotation converts while it parses, see [`angle_unit`]).
    #[doc(hidden)]
    fn in_angle_unit(self, _k: f32) -> Self {
        self
    }
}

thread_local! {
    static ANGLE_UNIT: std::cell::Cell<f64> = const { std::cell::Cell::new(1.0) };
}

/// The factor from the angle unit of the file being read to radians (19775-1 4.3.6 and the
/// UNIT statement): every SFRotation and MFRotation angle parsed on this thread is multiplied
/// by it. 1 unless a loader set it; `set_angle_unit` returns the previous value to restore.
pub fn angle_unit() -> f64 {
    ANGLE_UNIT.get()
}

#[doc(hidden)]
pub fn set_angle_unit(k: f64) -> f64 {
    ANGLE_UNIT.replace(k)
}

impl FieldValue for f32 {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        fixed::<1>(s).map(|[x]| x) // 🦀 destructure a 1-element array
    }
    fn in_angle_unit(self, k: f32) -> Self {
        self * k
    }
}

impl FieldValue for i32 {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        let v = ints(s)?;
        match v.as_slice() {
            [x] => Ok(*x),
            _ => Err(FieldError::WrongCount { expected: 1, found: v.len() }),
        }
    }
}

impl FieldValue for bool {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        // X3D XML says `true`/`false`; VRML-era files often say TRUE/FALSE.
        match s.trim() {
            "true" | "TRUE" => Ok(true),
            "false" | "FALSE" => Ok(false),
            other => Err(FieldError::BadBool(other.to_owned())),
        }
    }
}

impl FieldValue for Vec2 {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        fixed::<2>(s).map(Vec2::from)
    }
}

impl FieldValue for Vec3 {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        fixed::<3>(s).map(Vec3::from)
    }
}

impl FieldValue for Vec4 {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        fixed::<4>(s).map(Vec4::from)
    }
}

/// SFRotation is `axisX axisY axisZ angle` (radians), stored as a quaternion.
/// 🎨 SFRotation is read in f64 and turned into a quaternion *before* it is
/// rounded to f32. `0 1 0 3.14159265` is just under π, so its quaternion's w
/// is +1.8e-9 and the shortest arc from identity turns forward; rounded to f32
/// first, the angle becomes 3.1415927 (just over π), w turns negative and a
/// shortest-arc slerp spins the other way (found by the behaviour judge).
impl FieldValue for Quat {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        let [x, y, z, angle] = fixed_f64::<4>(s)?;
        Ok(rotation_f64(glam::DVec3::new(x, y, z), angle * angle_unit()))
    }
}

/// Axis-angle → quaternion, tolerating a zero axis (common in exported files).
pub fn rotation(axis: Vec3, angle: f32) -> Quat {
    rotation_f64(axis.as_dvec3(), f64::from(angle))
}

/// [`rotation`] from f64 values: the quaternion is computed in f64, then rounded.
pub fn rotation_f64(axis: glam::DVec3, angle: f64) -> Quat {
    // 🦀 `try_normalize` returns `Option<DVec3>`: `None` for a zero-length axis.
    axis.try_normalize().map_or(Quat::IDENTITY, |a| glam::DQuat::from_axis_angle(a, angle).as_quat())
}

fn doubles(s: &str) -> Result<Vec<f64>, FieldError> {
    tokens(s).map(double).collect()
}

/// [`fixed`] in f64.
pub fn fixed_f64<const N: usize>(s: &str) -> Result<[f64; N], FieldError> {
    <[f64; N]>::try_from(doubles(s)?).map_err(|v| FieldError::WrongCount { expected: N, found: v.len() })
}

impl FieldValue for Vec<f32> {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        floats(s).collect()
    }
    fn in_angle_unit(self, k: f32) -> Self {
        self.into_iter().map(|x| x * k).collect()
    }
}

impl FieldValue for Vec<i32> {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        ints(s)
    }
}

impl FieldValue for Vec<Vec2> {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        Ok(grouped::<2>(s)?.into_iter().map(Vec2::from).collect())
    }
}

impl FieldValue for Vec<Vec3> {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        Ok(grouped::<3>(s)?.into_iter().map(Vec3::from).collect())
    }
}

impl FieldValue for Vec<Vec4> {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        Ok(grouped::<4>(s)?.into_iter().map(Vec4::from).collect())
    }
}

impl FieldValue for f64 {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        <[f64; 1]>::try_from(doubles(s)?)
            .map(|[x]| x)
            .map_err(|v| FieldError::WrongCount { expected: 1, found: v.len() })
    }
}

/// SFVec3d: geospatial coordinates stay in f64.
impl FieldValue for glam::DVec3 {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        fixed_f64::<3>(s).map(glam::DVec3::from)
    }
}

/// MFVec3d.
impl FieldValue for Vec<glam::DVec3> {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        let v = doubles(s)?;
        if v.len() % 3 != 0 {
            return Err(FieldError::NotAMultiple { group: 3, found: v.len() });
        }
        Ok(v.chunks_exact(3).map(|r| glam::DVec3::new(r[0], r[1], r[2])).collect())
    }
}

/// MFDouble.
impl FieldValue for Vec<f64> {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        doubles(s)
    }
}

/// MFRotation: groups of four (axis x y z, angle).
impl FieldValue for Vec<Quat> {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        let v = doubles(s)?;
        if v.len() % 4 != 0 {
            return Err(FieldError::NotAMultiple { group: 4, found: v.len() });
        }
        let k = angle_unit();
        Ok(v.chunks_exact(4).map(|r| rotation_f64(glam::DVec3::new(r[0], r[1], r[2]), r[3] * k)).collect())
    }
}

/// MFBool: `true false TRUE …`.
impl FieldValue for Vec<bool> {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        tokens(s).map(bool::parse_field).collect()
    }
}

/// MFString: `'"EXAMINE" "ANY"'` → `["EXAMINE", "ANY"]`.
///
/// Each string is in double quotes; inside one, `\"` is a quote and `\\` a backslash
/// (19776-1 5.3.14, SFString). A backslash before anything else is kept as it is, so a
/// Windows path written with single backslashes survives. Text between strings is
/// ignored, and an unclosed string runs to the end. A value with no quote at all is one
/// string, as many exporters write `url='file.png'`.
impl FieldValue for Vec<String> {
    fn parse_field(s: &str) -> Result<Self, FieldError> {
        if !s.contains('"') {
            return Ok(vec![s.trim().to_owned()]);
        }
        let mut out = Vec::new();
        let mut chars = s.chars();
        while chars.by_ref().any(|c| c == '"') {
            let mut item = String::new();
            while let Some(c) = chars.next() {
                match c {
                    '"' => break,
                    '\\' => match chars.clone().next() {
                        Some(e @ ('"' | '\\')) => {
                            item.push(e);
                            chars.next();
                        }
                        _ => item.push('\\'),
                    },
                    c => item.push(c),
                }
            }
            out.push(item);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commas_and_whitespace_both_separate() {
        let v: Vec<Vec3> = FieldValue::parse_field("0 0 0, 1,0,0\n2 0 0").unwrap();
        assert_eq!(v, [Vec3::ZERO, Vec3::X, Vec3::X * 2.0]);
    }

    #[test]
    fn errors_are_descriptive() {
        let e = f32::parse_field("abc").unwrap_err();
        assert_eq!(e.to_string(), "`abc` is not a number");
        let e = grouped::<3>("1 2 3 4").unwrap_err();
        assert_eq!(e, FieldError::NotAMultiple { group: 3, found: 4 });
    }

    #[test]
    fn booleans_accept_vrml_case() {
        assert!(bool::parse_field("TRUE").unwrap());
        assert!(!bool::parse_field(" false ").unwrap());
        assert!(bool::parse_field("yes").is_err());
    }

    #[test]
    fn zero_axis_rotation_is_identity() {
        assert_eq!(Quat::parse_field("0 0 0 1.57").unwrap(), Quat::IDENTITY);
    }

    #[test]
    fn rotations_keep_the_side_of_pi_they_were_written_on() {
        // 3.14159265 < π < 3.1415927 (its nearest f32): w keeps its sign.
        let under = Quat::parse_field("0 1 0 3.14159265").unwrap();
        let over = Quat::parse_field("0 1 0 3.141593").unwrap();
        assert!(under.w > 0.0 && over.w < 0.0, "{under} {over}");
        let v: Vec<Quat> = FieldValue::parse_field("0 1 0 0, 0 1 0 3.14159265").unwrap();
        assert!(v[0].dot(v[1]) > 0.0, "identity → just under π is a forward turn");
        assert!(Vec::<Quat>::parse_field("0 1 0").is_err());
    }

    #[test]
    fn mfstring() {
        let v: Vec<String> = FieldValue::parse_field(r#""EXAMINE" "ANY""#).unwrap();
        assert_eq!(v, ["EXAMINE", "ANY"]);
    }

    #[test]
    fn scientific_notation() {
        assert_eq!(f32::parse_field("1e-3").unwrap(), 0.001);
        assert_eq!(f32::parse_field("+.5E+1").unwrap(), 5.0);
    }

    #[test]
    fn non_finite_numbers_are_refused() {
        for bad in ["NaN", "nan", "inf", "-inf", "infinity", "1e39", "-1e39"] {
            assert!(f32::parse_field(bad).is_err(), "{bad}");
            assert!(Vec3::parse_field(&format!("0 {bad} 0")).is_err(), "{bad}");
        }
        assert!(Quat::parse_field("0 1 0 NaN").is_err());
        assert!(Vec::<Quat>::parse_field("0 1 0 0 0 1 0 inf").is_err());
        assert!(f64::parse_field("inf").is_err() && f64::parse_field("1e309").is_err());
        assert_eq!(f64::parse_field(" 1e300 ").unwrap(), 1e300, "large but finite doubles are fine");
        assert!(f64::parse_field("1 2").is_err(), "an SFTime is one number");
        assert_eq!(f32::parse_field("3.4e38").unwrap(), 3.4e38);
    }

    #[test]
    fn sfint32_takes_hex() {
        assert_eq!(i32::parse_field("0x10").unwrap(), 16);
        assert_eq!(i32::parse_field("0XfF").unwrap(), 255);
        assert_eq!(i32::parse_field("-0x10").unwrap(), -16);
        assert_eq!(i32::parse_field("0xFFFFFFFF").unwrap(), -1, "32 bits kept, as SFImage pixels are");
        assert_eq!(ints("1, -1 +2 0x7FFFFFFF").unwrap(), [1, -1, 2, i32::MAX]);
        for bad in ["0x", "0x-1", "0x+1", "0x100000000", "1.5", "0b1", "--1"] {
            assert!(i32::parse_field(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn mfstring_escapes() {
        let v: Vec<String> = FieldValue::parse_field(r#""say \"hi\"" "back\\slash" "C:\models\a.png""#).unwrap();
        assert_eq!(v, [r#"say "hi""#, r"back\slash", r"C:\models\a.png"]);
        let v: Vec<String> = FieldValue::parse_field(r#""" "a""#).unwrap();
        assert_eq!(v, ["", "a"], "an empty string is a string");
        let v: Vec<String> = FieldValue::parse_field(r#""open"#).unwrap();
        assert_eq!(v, ["open"]);
        let v: Vec<String> = FieldValue::parse_field("plain.png").unwrap();
        assert_eq!(v, ["plain.png"]);
        let v: Vec<String> = FieldValue::parse_field(r#""ecmascript: x = \"a,b\";""#).unwrap();
        assert_eq!(v, [r#"ecmascript: x = "a,b";"#]);
    }
}

/// Decode standard base64 (RFC 4648, `=` padding optional, whitespace
/// ignored), as found in `data:…;base64,` urls. `None` on a bad character.
pub fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let value = |c: u8| match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    };
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in text.bytes().filter(|c| !c.is_ascii_whitespace() && *c != b'=') {
        acc = (acc << 6) | u32::from(value(c)?);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod base64_tests {
    #[test]
    fn decodes_rfc4648_vectors() {
        for (enc, dec) in
            [("", ""), ("Zg==", "f"), ("Zm8=", "fo"), ("Zm9v", "foo"), ("Zm9vYmFy", "foobar"), ("Zm9v\nYmE", "fooba")]
        {
            assert_eq!(super::base64_decode(enc).unwrap(), dec.as_bytes(), "{enc}");
        }
        assert!(super::base64_decode("Zm9v!").is_none());
    }
}
