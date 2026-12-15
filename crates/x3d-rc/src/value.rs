//! Field values: parsed from the XML encoding, written and read in the X3D JSON encoding's value
//! forms (X3DRC 0.1, "Values"), and checked with JSON Pointers into a rejected value.

use serde_json::{Value as Json, json};

/// One field value. An SF value holds `width` components; an MF value holds whole elements.
#[derive(Debug, Clone, PartialEq)]
pub enum Val {
    B(Vec<bool>),
    I(Vec<i32>),
    F(Vec<f32>),
    D(Vec<f64>),
    S(Vec<String>),
    /// Node indices into the world; `None` is NULL.
    N(Vec<Option<usize>>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Bool,
    Int,
    Float,
    Double,
    Str,
    Node,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub kind: Kind,
    /// Components per element.
    pub width: usize,
    pub mf: bool,
}

pub fn shape(ty: &str) -> Option<Shape> {
    let mf = ty.starts_with("MF");
    let base = ty.get(2..)?;
    let (kind, width) = match base {
        "Bool" => (Kind::Bool, 1),
        "Int32" | "Image" => (Kind::Int, 1),
        "Float" => (Kind::Float, 1),
        "Double" | "Time" => (Kind::Double, 1),
        "String" => (Kind::Str, 1),
        "Node" => (Kind::Node, 1),
        "Vec2f" => (Kind::Float, 2),
        "Vec3f" | "Color" => (Kind::Float, 3),
        "Vec4f" | "ColorRGBA" | "Rotation" => (Kind::Float, 4),
        "Matrix3f" => (Kind::Float, 9),
        "Matrix4f" => (Kind::Float, 16),
        "Vec2d" => (Kind::Double, 2),
        "Vec3d" => (Kind::Double, 3),
        "Vec4d" => (Kind::Double, 4),
        "Matrix3d" => (Kind::Double, 9),
        "Matrix4d" => (Kind::Double, 16),
        _ => return None,
    };
    Some(Shape { kind, width, mf })
}

impl Val {
    pub fn empty(kind: Kind) -> Self {
        match kind {
            Kind::Bool => Val::B(Vec::new()),
            Kind::Int => Val::I(Vec::new()),
            Kind::Float => Val::F(Vec::new()),
            Kind::Double => Val::D(Vec::new()),
            Kind::Str => Val::S(Vec::new()),
            Kind::Node => Val::N(Vec::new()),
        }
    }

    /// Components (not elements).
    pub fn len(&self) -> usize {
        match self {
            Val::B(v) => v.len(),
            Val::I(v) => v.len(),
            Val::F(v) => v.len(),
            Val::D(v) => v.len(),
            Val::S(v) => v.len(),
            Val::N(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Elements `[a, b)` of width `w`, removed or replaced.
    pub fn splice(&mut self, a: usize, b: usize, with: &Val) {
        fn sp<T: Clone>(v: &mut Vec<T>, a: usize, b: usize, w: &[T]) {
            v.splice(a..b, w.iter().cloned());
        }
        match (self, with) {
            (Val::B(v), Val::B(w)) => sp(v, a, b, w),
            (Val::I(v), Val::I(w)) => sp(v, a, b, w),
            (Val::F(v), Val::F(w)) => sp(v, a, b, w),
            (Val::D(v), Val::D(w)) => sp(v, a, b, w),
            (Val::S(v), Val::S(w)) => sp(v, a, b, w),
            (Val::N(v), Val::N(w)) => sp(v, a, b, w),
            _ => {}
        }
    }

    pub fn nodes(&self) -> Vec<usize> {
        match self {
            Val::N(v) => v.iter().flatten().copied().collect(),
            _ => Vec::new(),
        }
    }
}

/// Split an attribute into number or word tokens (whitespace and commas separate).
fn words(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c: char| c.is_whitespace() || c == ',').filter(|w| !w.is_empty())
}

/// MFString text in the XML encoding: quoted items with `\\` and `\"` escapes.
pub fn mf_strings(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut it = text.chars();
    while let Some(c) = it.next() {
        if c != '"' {
            continue;
        }
        let mut s = String::new();
        while let Some(c) = it.next() {
            match c {
                '\\' => s.extend(it.next()),
                '"' => break,
                c => s.push(c),
            }
        }
        out.push(s);
    }
    out
}

fn int_token(w: &str) -> Option<i32> {
    if let Some(h) = w.strip_prefix("0x").or_else(|| w.strip_prefix("0X")) {
        return u32::from_str_radix(h, 16).ok().map(|v| v as i32);
    }
    w.parse::<i64>().ok().and_then(|v| i32::try_from(v).ok())
}

/// A value from the XML encoding's attribute text (lenient: what does not parse is dropped).
pub fn parse_attr(ty: &str, text: &str) -> Option<Val> {
    let sh = shape(ty)?;
    Some(match sh.kind {
        Kind::Bool => Val::B(words(text).map(|w| w.eq_ignore_ascii_case("true")).collect()),
        Kind::Int => Val::I(words(text).filter_map(int_token).collect()),
        Kind::Float => Val::F(words(text).filter_map(|w| w.parse::<f32>().ok()).collect()),
        Kind::Double => Val::D(words(text).filter_map(|w| w.parse::<f64>().ok()).collect()),
        Kind::Str if sh.mf => {
            Val::S(if text.contains('"') { mf_strings(text) } else { words(text).map(str::to_owned).collect() })
        }
        Kind::Str => Val::S(vec![text.to_owned()]),
        Kind::Node => Val::N(if sh.mf { Vec::new() } else { vec![None] }),
    })
}

/// The value a field holds before anything sets it.
pub fn default_of(ty: &str, default: Option<&str>) -> Option<Val> {
    let sh = shape(ty)?;
    if sh.kind == Kind::Node {
        return Some(Val::N(if sh.mf { Vec::new() } else { vec![None] }));
    }
    match default {
        Some(d) => parse_attr(ty, d),
        None => Some(if sh.mf || sh.kind != Kind::Str { Val::empty(sh.kind) } else { Val::S(vec![String::new()]) }),
    }
}

/// A float as the shortest decimal that gives the same f32 back.
pub fn f32_json(x: f32) -> Json {
    if !x.is_finite() {
        return non_finite(f64::from(x));
    }
    let shortest: f64 = format!("{x}").parse().unwrap_or(f64::from(x));
    Json::from(shortest)
}

fn f64_json(x: f64) -> Json {
    if !x.is_finite() { non_finite(x) } else { Json::from(x) }
}

fn non_finite(x: f64) -> Json {
    Json::from(if x.is_nan() {
        "NaN"
    } else if x > 0.0 {
        "Infinity"
    } else {
        "-Infinity"
    })
}

/// A value in its wire form. `node` writes a reference (a handle) or `null`.
pub fn to_json(ty: &str, v: &Val, node: &mut dyn FnMut(usize) -> Json) -> Json {
    let Some(sh) = shape(ty) else { return Json::Null };
    let items: Vec<Json> = match v {
        Val::B(x) => x.iter().map(|&b| Json::from(b)).collect(),
        Val::I(x) => x.iter().map(|&i| Json::from(i)).collect(),
        Val::F(x) => x.iter().map(|&f| f32_json(f)).collect(),
        Val::D(x) => x.iter().map(|&f| f64_json(f)).collect(),
        Val::S(x) => x.iter().map(|s| Json::from(s.as_str())).collect(),
        Val::N(x) => x.iter().map(|n| n.map_or(Json::Null, &mut *node)).collect(),
    };
    if sh.mf || sh.width > 1 || ty == "SFImage" {
        Json::Array(items)
    } else {
        items.into_iter().next().unwrap_or(Json::Null)
    }
}

/// Why a written value was refused: the JSON Pointer into it, and what it had to be.
#[derive(Debug, Clone, PartialEq)]
pub struct Refusal {
    pub pointer: String,
    pub message: String,
    pub range: Option<(f64, f64)>,
    pub tokens: Option<Vec<String>>,
}

impl Refusal {
    fn at(pointer: impl Into<String>, message: impl Into<String>) -> Self {
        Self { pointer: pointer.into(), message: message.into(), range: None, tokens: None }
    }
}

/// The private-use marker that stands for a lone surrogate the JSON text held (see
/// [`mark_lone_surrogates`]); a string holding it is refused.
pub const LONE_SURROGATE: char = '\u{FFFF}';

/// JSON text in which every `\uD800`–`\uDFFF` escape that is not half of a pair becomes `￿`,
/// so the message still parses and the value holding it can be refused on its own.
pub fn mark_lone_surrogates(text: &str) -> std::borrow::Cow<'_, str> {
    if !text.contains("\\u") {
        return text.into();
    }
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let hex = |s: &[u8]| std::str::from_utf8(s).ok().and_then(|h| u16::from_str_radix(h, 16).ok());
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            if b[i + 1] == b'u' && i + 6 <= b.len() {
                if let Some(u) = hex(&b[i + 2..i + 6]) {
                    let high = (0xD800..0xDC00).contains(&u);
                    let low = (0xDC00..0xE000).contains(&u);
                    let pair_low = i + 12 <= b.len()
                        && &b[i + 6..i + 8] == b"\\u"
                        && hex(&b[i + 8..i + 12]).is_some_and(|l| (0xDC00..0xE000).contains(&l));
                    if (high && !pair_low) || low {
                        out.push_str("\\uffff");
                        i += 6;
                        continue;
                    }
                    if high {
                        out.push_str(&text[i..i + 12]);
                        i += 12;
                        continue;
                    }
                }
            }
            // The backslash and the whole character after it (which may be more than one byte: never
            // slice through it).
            let next = text[i + 1..].chars().next().map_or(0, char::len_utf8);
            out.push_str(&text[i..i + 1 + next]);
            i += 1 + next;
            continue;
        }
        let ch = text[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8().max(1);
    }
    out.into()
}

fn one(kind: Kind, j: &Json, ptr: &str) -> Result<Val, Refusal> {
    let bad = |m: &str| Refusal::at(ptr, m);
    Ok(match kind {
        Kind::Bool => Val::B(vec![j.as_bool().ok_or_else(|| bad("expected a boolean"))?]),
        Kind::Int => {
            let n = j.as_number().ok_or_else(|| bad("expected an integer"))?;
            let v = if let Some(i) = n.as_i64() {
                i
            } else {
                let f = n.as_f64().unwrap_or(f64::NAN);
                if f.fract() != 0.0 || !f.is_finite() {
                    return Err(bad("expected an integer"));
                }
                f as i64
            };
            Val::I(vec![i32::try_from(v).map_err(|_| bad("integer outside int32"))?])
        }
        Kind::Float => {
            let f = j.as_f64().ok_or_else(|| bad("expected a number"))?;
            if !f.is_finite() || f.abs() > f64::from(f32::MAX) {
                return Err(bad("number outside single-precision range"));
            }
            Val::F(vec![f as f32])
        }
        Kind::Double => {
            let f = j.as_f64().ok_or_else(|| bad("expected a number"))?;
            if !f.is_finite() {
                return Err(bad("expected a finite number"));
            }
            Val::D(vec![f])
        }
        Kind::Str => {
            let s = j.as_str().ok_or_else(|| bad("expected a string"))?;
            if s.contains(LONE_SURROGATE) {
                return Err(bad("not a Unicode scalar value (a lone surrogate)"));
            }
            Val::S(vec![s.to_owned()])
        }
        Kind::Node => return Err(bad("node-valued fields are not writable")),
    })
}

fn append(acc: &mut Option<Val>, v: Val) {
    match acc {
        None => *acc = Some(v),
        Some(a) => {
            let n = a.len();
            a.splice(n, n, &v);
        }
    }
}

/// A whole value of type `ty` from its wire form.
pub fn from_json(ty: &str, j: &Json) -> Result<Val, Refusal> {
    let sh = shape(ty).ok_or_else(|| Refusal::at("", format!("{ty} values are not writable")))?;
    if !sh.mf && sh.width == 1 && ty != "SFImage" {
        return one(sh.kind, j, "");
    }
    let arr = j.as_array().ok_or_else(|| Refusal::at("", "expected an array"))?;
    if !sh.mf && arr.len() != sh.width {
        return Err(Refusal::at("", format!("expected {} numbers", sh.width)));
    }
    if sh.mf && arr.len() % sh.width != 0 {
        return Err(Refusal::at("", format!("expected a multiple of {} numbers", sh.width)));
    }
    let mut acc = None;
    for (i, item) in arr.iter().enumerate() {
        append(&mut acc, one(sh.kind, item, &format!("/{i}"))?);
    }
    Ok(acc.unwrap_or_else(|| Val::empty(sh.kind)))
}

/// One element of the MF type `ty` (for setIndex and append).
pub fn element_from_json(ty: &str, j: &Json) -> Result<Val, Refusal> {
    let sh = shape(ty).ok_or_else(|| Refusal::at("", "not writable"))?;
    let sf = format!("SF{}", &ty[2..]);
    if sh.width == 1 {
        return one(sh.kind, j, "");
    }
    from_json(&sf, j)
}

/// Check an enumerated or ranged value: (tokens, inclusive range) → Ok or the refusal.
pub fn check_limits(v: &Val, tokens: Option<&[String]>, range: Option<(f64, f64)>) -> Result<(), Refusal> {
    if let (Some(t), Val::S(items)) = (tokens, v) {
        if let Some(bad) = items.iter().find(|s| !t.contains(s)) {
            let mut r = Refusal::at("", format!("{bad:?} is not one of the field's tokens"));
            r.tokens = Some(t.to_vec());
            return Err(r);
        }
    }
    if let Some((lo, hi)) = range {
        let nums: Vec<f64> = match v {
            Val::I(x) => x.iter().map(|&i| f64::from(i)).collect(),
            Val::F(x) => x.iter().map(|&f| f64::from(f)).collect(),
            Val::D(x) => x.clone(),
            _ => Vec::new(),
        };
        if nums.iter().any(|&n| n < lo || n > hi) {
            let mut r = Refusal::at("", "outside the field's range");
            r.range = Some((lo, hi));
            return Err(r);
        }
    }
    Ok(())
}

pub fn refusal_data(r: &Refusal) -> Json {
    let mut d = json!({"kind": "invalid_value", "pointer": r.pointer});
    if let Some((lo, hi)) = r.range {
        d["range"] = json!([num(lo), num(hi)]);
    }
    if let Some(t) = &r.tokens {
        d["tokens"] = json!(t);
    }
    d
}

/// A number as an integer when it is one (so a range [0, 1] reads back as written).
pub fn num(x: f64) -> Json {
    if x.fract() == 0.0 && x.abs() < 9.0e15 { Json::from(x as i64) } else { Json::from(x) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A backslash before a multi-byte character must not split it (a panic would stop the server for
    /// every client): the text passes through unchanged, and lone surrogates are still marked.
    #[test]
    fn a_backslash_before_a_multibyte_character_is_kept_whole() {
        let text = "{\"a\": \"\\é \\u00e9 \\\u{1F600}\"}";
        assert_eq!(mark_lone_surrogates(text), text);
        let lone = "{\"a\": \"\\é\\ud800\"}";
        assert_eq!(mark_lone_surrogates(lone), "{\"a\": \"\\é\\uffff\"}");
    }
}
