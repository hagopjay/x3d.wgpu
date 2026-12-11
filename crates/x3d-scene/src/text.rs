//! `Text` and `FontStyle`: strings laid out and filled into flat triangles in the local XY plane.
//!
//! 🎨 **How a glyph becomes triangles.** A font stores each letter as closed outlines of lines and Bézier
//! curves (an "o" is two: the outside, and the hole). `ttf-parser` reads them from the bundled fonts,
//! lyon flattens the curves and fills the outlines by the non-zero rule (so holes stay open), and the
//! layout places each letter's triangles: `size` units per em, lines `size × spacing` apart, justified
//! as `FontStyle.justify` says (19775-1 15.2.2.3).
//!
//! The fonts are subsets of DejaVu (`fonts/LICENSE`): **SERIF** (the default), **SANS** and **TYPEWRITER**,
//! each plain and bold. ITALIC is the plain face slanted. A family name we don't have falls back to the
//! next one in the list, then SERIF, as the spec allows.
//!
//! Pairs are kerned from the font's `kern` table; [`TextLayout::bounds`] gives X3D's `textBounds` and
//! `lineBounds`. Not yet: right-to-left scripts, glyphs outside the
//! subsets (drawn as the font's missing-glyph box).

use std::collections::HashMap;

use glam::{Vec2, Vec3};
use lyon_tessellation::math::point;
use lyon_tessellation::path::Path;
use lyon_tessellation::{BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, VertexBuffers};

use crate::scene::{Aabb, Mesh, Topology, Vertex};

const FONTS: [&[u8]; 6] = [
    include_bytes!("../fonts/DejaVuSerif.ttf"),
    include_bytes!("../fonts/DejaVuSerif-Bold.ttf"),
    include_bytes!("../fonts/DejaVuSans.ttf"),
    include_bytes!("../fonts/DejaVuSans-Bold.ttf"),
    include_bytes!("../fonts/DejaVuSansMono.ttf"),
    include_bytes!("../fonts/DejaVuSansMono-Bold.ttf"),
];

/// How far an ITALIC face leans (x per unit of height).
const SLANT: f32 = 0.2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Family {
    #[default]
    Serif,
    Sans,
    Typewriter,
}

/// FontStyle's `justify` values. `First` and `Begin` differ only on the minor axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Justify {
    First,
    Begin,
    Middle,
    End,
}

impl Justify {
    fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_uppercase().as_str() {
            "FIRST" => Self::First,
            "BEGIN" => Self::Begin,
            "MIDDLE" => Self::Middle,
            "END" => Self::End,
            _ => return None,
        })
    }
}

/// A font file a FontLibrary (X3D 4.1) loaded: TrueType or OpenType bytes, shared by every Text that names
/// it. Equal when it is the same load.
#[derive(Debug, Clone)]
pub struct LoadedFont {
    pub data: std::sync::Arc<[u8]>,
    /// The name FontStyle.family matches (the library's `family`, or the font's own family name).
    pub family: String,
}

impl PartialEq for LoadedFont {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.data, &other.data)
    }
}

impl LoadedFont {
    /// Check the bytes are a font this renderer can read, and name it.
    pub fn new(data: Vec<u8>, alias: &str) -> Result<Self, String> {
        let face = ttf_parser::Face::parse(&data, 0).map_err(|e| format!("not a TrueType / OpenType font ({e})"))?;
        let family = if alias.trim().is_empty() {
            face.names()
                .into_iter()
                .filter(|n| {
                    n.name_id == ttf_parser::name_id::TYPOGRAPHIC_FAMILY || n.name_id == ttf_parser::name_id::FAMILY
                })
                .find_map(|n| n.to_string())
                .ok_or("the font names no family")?
        } else {
            alias.trim().to_owned()
        };
        Ok(Self { data: data.into(), family })
    }
}

/// A FontStyle's fields (the defaults are X3D's).
#[derive(Debug, Clone, PartialEq)]
pub struct FontStyle {
    pub family: Family,
    /// A FontLibrary font named in `family` before any of the three built-in ones: drawn instead of them
    /// (BOLD uses the same face; ITALIC slants it as usual).
    pub font: Option<LoadedFont>,
    pub bold: bool,
    pub italic: bool,
    pub size: f32,
    pub spacing: f32,
    /// [major, minor].
    pub justify: [Justify; 2],
    pub horizontal: bool,
    pub left_to_right: bool,
    pub top_to_bottom: bool,
}

impl Default for FontStyle {
    fn default() -> Self {
        Self {
            family: Family::Serif,
            font: None,
            bold: false,
            italic: false,
            size: 1.0,
            spacing: 1.0,
            justify: [Justify::Begin, Justify::First],
            horizontal: true,
            left_to_right: true,
            top_to_bottom: true,
        }
    }
}

impl FontStyle {
    /// From FontStyle's `family`, `style` and `justify` strings (the numbers and flags are set directly).
    pub fn with_names(mut self, family: &[String], style: &str, justify: &[String]) -> Self {
        self.family = family
            .iter()
            .find_map(|f| match f.trim().to_ascii_uppercase().as_str() {
                "SERIF" => Some(Family::Serif),
                "SANS" => Some(Family::Sans),
                "TYPEWRITER" => Some(Family::Typewriter),
                _ => None,
            })
            .unwrap_or_default();
        let style = style.trim().to_ascii_uppercase();
        self.bold = style.contains("BOLD");
        self.italic = style.contains("ITALIC");
        let major = justify.first().and_then(|j| Justify::parse(j)).unwrap_or(Justify::Begin);
        let minor = justify.get(1).and_then(|j| Justify::parse(j)).unwrap_or(Justify::First);
        self.justify = [major, minor];
        self
    }

    /// The bytes of the font this style draws with.
    fn font_data(&self) -> &[u8] {
        match &self.font {
            Some(f) => &f.data,
            None => FONTS[self.face_index()],
        }
    }

    fn face_index(&self) -> usize {
        let f = match self.family {
            Family::Serif => 0,
            Family::Sans => 2,
            Family::Typewriter => 4,
        };
        f + usize::from(self.bold)
    }
}

/// Everything a Text draws from.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TextLayout {
    pub strings: Vec<String>,
    /// Per line: stretch or squeeze it to this length (0: as it is).
    pub length: Vec<f32>,
    /// No line longer than this (0: no limit).
    pub max_extent: f32,
    pub style: FontStyle,
}

/// One glyph's filled outline in font units: points and triangles.
type Fill = (Vec<Vec2>, Vec<[u32; 3]>);

/// Fill the outlines of glyph `id` (curves flattened to `tolerance` font units).
fn fill_glyph(face: &ttf_parser::Face<'_>, id: ttf_parser::GlyphId, tolerance: f32) -> Fill {
    struct Builder {
        path: lyon_tessellation::path::path::Builder,
        open: bool,
    }
    impl ttf_parser::OutlineBuilder for Builder {
        fn move_to(&mut self, x: f32, y: f32) {
            if self.open {
                self.path.end(true);
            }
            self.path.begin(point(x, y));
            self.open = true;
        }
        fn line_to(&mut self, x: f32, y: f32) {
            self.path.line_to(point(x, y));
        }
        fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
            self.path.quadratic_bezier_to(point(x1, y1), point(x, y));
        }
        fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
            self.path.cubic_bezier_to(point(x1, y1), point(x2, y2), point(x, y));
        }
        fn close(&mut self) {
            if std::mem::take(&mut self.open) {
                self.path.end(true);
            }
        }
    }
    let mut b = Builder { path: Path::builder(), open: false };
    if face.outline_glyph(id, &mut b).is_none() {
        return (Vec::new(), Vec::new()); // a space
    }
    if b.open {
        b.path.end(true);
    }
    let path = b.path.build();
    let mut buffers: VertexBuffers<Vec2, u32> = VertexBuffers::new();
    let options = FillOptions::tolerance(tolerance).with_fill_rule(FillRule::NonZero);
    let filled = FillTessellator::new().tessellate_path(
        &path,
        &options,
        &mut BuffersBuilder::new(&mut buffers, |v: FillVertex| Vec2::new(v.position().x, v.position().y)),
    );
    if filled.is_err() {
        return (Vec::new(), Vec::new());
    }
    let tris = buffers.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
    (buffers.vertices, tris)
}

/// Shift and scale every point so `span` (lo, hi) along `axis` lands where `justify` puts it.
fn place(lo: f32, hi: f32, justify: Justify) -> f32 {
    match justify {
        Justify::First | Justify::Begin => -lo,
        Justify::Middle => -(lo + hi) * 0.5,
        Justify::End => -hi,
    }
}

impl TextLayout {
    /// Each line's glyphs placed along its own axis from 0 (glyph, offset), kerned when the font
    /// has a `kern` table and the text is horizontal; and each line's natural length.
    #[allow(clippy::type_complexity)]
    fn pen_positions(
        &self,
        face: &ttf_parser::Face<'_>,
        scale: f32,
    ) -> (Vec<Vec<(ttf_parser::GlyphId, f32)>>, Vec<f32>) {
        let st = &self.style;
        let kern = face.tables().kern;
        let pair = |a: ttf_parser::GlyphId, b: ttf_parser::GlyphId| -> f32 {
            kern.map_or(0.0, |k| {
                k.subtables
                    .into_iter()
                    .filter(|t| t.horizontal && !t.variable && !t.has_cross_stream)
                    .find_map(|t| t.glyphs_kerning(a, b))
                    .map_or(0.0, |v| f32::from(v) * scale)
            })
        };
        let mut extents = Vec::with_capacity(self.strings.len());
        let lines = self
            .strings
            .iter()
            .map(|s| {
                let mut pen = 0.0;
                let mut prev: Option<ttf_parser::GlyphId> = None;
                let line: Vec<_> = s
                    .chars()
                    .filter(|c| !c.is_control())
                    .map(|c| {
                        let id = face.glyph_index(c).unwrap_or(ttf_parser::GlyphId(0));
                        if st.horizontal {
                            pen += prev.map_or(0.0, |p| pair(p, id));
                        }
                        prev = Some(id);
                        let at = pen;
                        pen += if st.horizontal {
                            f32::from(face.glyph_hor_advance(id).unwrap_or(0)) * scale
                        } else {
                            st.size
                        };
                        (id, at)
                    })
                    .collect();
                extents.push(pen);
                line
            })
            .collect();
        (lines, extents)
    }

    /// X3D `textBounds` and `lineBounds`: the size of the whole text and of each line, in the
    /// text's own units (after `length` and `maxExtent`).
    pub fn bounds(&self) -> (Vec2, Vec<Vec2>) {
        let st = &self.style;
        let Ok(face) = ttf_parser::Face::parse(st.font_data(), 0) else { return (Vec2::ZERO, Vec::new()) };
        let scale = st.size / f32::from(face.units_per_em()).max(1.0);
        let (_, extents) = self.pen_positions(&face, scale);
        let lines: Vec<Vec2> = extents
            .iter()
            .enumerate()
            .map(|(i, &natural)| {
                let mut len = match self.length.get(i) {
                    Some(&l) if l > 0.0 && natural > 0.0 => l,
                    _ => natural,
                };
                if self.max_extent > 0.0 && len > self.max_extent {
                    len = self.max_extent;
                }
                if st.horizontal { Vec2::new(len, st.size) } else { Vec2::new(st.size, len) }
            })
            .collect();
        let n = lines.len() as f32;
        let across = if n > 0.0 { (n - 1.0) * st.size * st.spacing + st.size } else { 0.0 };
        let along = lines.iter().map(|l| if st.horizontal { l.x } else { l.y }).fold(0.0, f32::max);
        let text = if st.horizontal { Vec2::new(along, across) } else { Vec2::new(across, along) };
        (text, lines)
    }

    /// The filled text in its local XY plane: points and triangles.
    pub fn fill(&self) -> Fill {
        let st = &self.style;
        let Ok(face) = ttf_parser::Face::parse(st.font_data(), 0) else { return (Vec::new(), Vec::new()) };
        let em = f32::from(face.units_per_em()).max(1.0);
        let scale = st.size / em;
        let ascent = f32::from(face.ascender()) * scale;
        let descent = f32::from(face.descender()) * scale; // negative
        let step = st.size * st.spacing;
        let mut cache: HashMap<u16, Fill> = HashMap::new();
        let mut points: Vec<Vec2> = Vec::new();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        let (lines, extents) = self.pen_positions(&face, scale);
        let extent = |i: usize| extents[i];
        // Lines (or columns) go down (topToBottom) or right (leftToRight, vertical text).
        for (i, line) in lines.iter().enumerate() {
            let natural = extent(i);
            let mut stretch = match self.length.get(i) {
                Some(&l) if l > 0.0 && natural > 0.0 => l / natural,
                _ => 1.0,
            };
            if self.max_extent > 0.0 && natural * stretch > self.max_extent {
                stretch = self.max_extent / natural;
            }
            let first = points.len();
            for &(id, at) in line {
                let (gp, gt) = cache.entry(id.0).or_insert_with(|| fill_glyph(&face, id, em * 0.002));
                let base = points.len() as u32;
                for &p in gp.iter() {
                    let mut q = p * scale;
                    if st.italic {
                        q.x += q.y * SLANT;
                    }
                    let q = if st.horizontal {
                        let x = (at + q.x) * stretch;
                        let x = if st.left_to_right { x } else { -natural * stretch + x };
                        let y = if st.top_to_bottom { -(i as f32) * step } else { i as f32 * step };
                        Vec2::new(x, y + q.y)
                    } else {
                        // A column: each glyph one `size` below the last (its top at the pen), centred on the column.
                        let along = (at + st.size) * stretch;
                        let y = if st.top_to_bottom { -along } else { along - st.size * stretch };
                        let col = if st.left_to_right { i as f32 * step } else { -(i as f32) * step };
                        let adv = f32::from(face.glyph_hor_advance(id).unwrap_or(0)) * scale;
                        Vec2::new(col + q.x - adv * 0.5, y + (q.y - descent) * stretch.min(1.0))
                    };
                    points.push(q);
                }
                tris.extend(gt.iter().map(|t| t.map(|k| k + base)));
            }
            // Major justification: each line on its own, along its axis.
            let (lo, hi) = if st.horizontal {
                let (a, b) = (0.0, natural * stretch);
                if st.left_to_right { (a, b) } else { (-b, a) }
            } else {
                let len = natural * stretch;
                if st.top_to_bottom { (-len, 0.0) } else { (0.0, len) }
            };
            let begin_is_low = if st.horizontal { st.left_to_right } else { !st.top_to_bottom };
            let j = st.justify[0];
            // BEGIN is the reading start: the low end for left-to-right / bottom-to-top, the high end otherwise.
            let shift = match (j, begin_is_low) {
                (Justify::Middle, _) => place(lo, hi, Justify::Middle),
                (Justify::First | Justify::Begin, true) | (Justify::End, false) => -lo,
                (Justify::First | Justify::Begin, false) | (Justify::End, true) => -hi,
            };
            for p in &mut points[first..] {
                if st.horizontal {
                    p.x += shift;
                } else {
                    p.y += shift;
                }
            }
        }
        // Minor justification: the block of lines, across them.
        let n = self.strings.len().max(1) as f32;
        let shift = if st.horizontal {
            // From the first line's baseline: the block's top and bottom.
            let (top, bottom) = if st.top_to_bottom {
                (ascent, -(n - 1.0) * step + descent)
            } else {
                ((n - 1.0) * step + ascent, descent)
            };
            let (first_edge, last_edge) = if st.top_to_bottom { (top, bottom) } else { (bottom, top) };
            match st.justify[1] {
                Justify::First => 0.0,
                Justify::Begin => -first_edge,
                Justify::Middle => -(top + bottom) * 0.5,
                Justify::End => -last_edge,
            }
        } else {
            let (left, right) = if st.left_to_right { (0.0, (n - 1.0) * step) } else { (-(n - 1.0) * step, 0.0) };
            let (first_edge, last_edge) = if st.left_to_right { (left, right) } else { (right, left) };
            match st.justify[1] {
                Justify::First | Justify::Begin => -first_edge,
                Justify::Middle => -(left + right) * 0.5,
                Justify::End => -last_edge,
            }
        };
        for p in &mut points {
            if st.horizontal {
                p.y += shift;
            } else {
                p.x += shift;
            }
        }
        (points, tris)
    }

    /// The text as a mesh (two-sided unless `solid`).
    pub fn mesh(&self, solid: bool) -> Mesh {
        let (points, tris) = self.fill();
        let (lo, hi) = bounds(&points);
        let mut m = crate::geometry2d::flat(&points, &tris, lo, hi);
        m.solid = solid;
        m
    }

    /// The text as `capacity` separate triangles (unused ones empty), so a ROUTE can rewrite the vertex
    /// buffer in place when `string` changes. Returns the vertices and whether it all fit.
    pub fn fixed_vertices(&self, capacity: usize) -> (Vec<Vertex>, bool) {
        let (points, tris) = self.fill();
        let (lo, hi) = bounds(&points);
        let size = (hi - lo).max(Vec2::splat(1e-12));
        let vertex = |p: Vec2| Vertex {
            position: p.extend(0.0).into(),
            normal: [0.0, 0.0, 1.0],
            color: [1.0; 4],
            texcoord: ((p - lo) / size).extend(0.0).into(),
        };
        let empty = Vertex { position: [0.0; 3], normal: [0.0, 0.0, 1.0], color: [1.0; 4], texcoord: [0.0; 3] };
        let mut v = Vec::with_capacity(capacity * 3);
        for &[a, b, c] in tris.iter().take(capacity) {
            let (pa, pb, pc) = (points[a as usize], points[b as usize], points[c as usize]);
            let corners = if (pb - pa).perp_dot(pc - pa) >= 0.0 { [pa, pb, pc] } else { [pa, pc, pb] };
            v.extend(corners.map(vertex));
        }
        v.resize(capacity * 3, empty);
        (v, tris.len() <= capacity)
    }

    /// A mesh of [`TextLayout::fixed_vertices`], with room around the text in its bounds (it may grow).
    pub fn fixed_mesh(&self, capacity: usize, solid: bool) -> Mesh {
        let (vertices, _) = self.fixed_vertices(capacity);
        let mut m = Mesh::new(Topology::Triangles, vertices, (0..capacity as u32 * 3).collect());
        m.solid = solid;
        let s = self.style.size;
        let room = Aabb { min: Vec3::new(-40.0 * s, -10.0 * s, 0.0), max: Vec3::new(40.0 * s, 10.0 * s, 0.0) };
        m.bounds = Aabb { min: m.bounds.min.min(room.min), max: m.bounds.max.max(room.max) };
        m
    }
}

fn bounds(points: &[Vec2]) -> (Vec2, Vec2) {
    if points.is_empty() {
        return (Vec2::ZERO, Vec2::ONE);
    }
    points.iter().fold((Vec2::INFINITY, Vec2::NEG_INFINITY), |(lo, hi), &p| (lo.min(p), hi.max(p)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(points: &[Vec2], tris: &[[u32; 3]]) -> f32 {
        tris.iter()
            .map(|&[a, b, c]| {
                let (pa, pb, pc) = (points[a as usize], points[b as usize], points[c as usize]);
                0.5 * (pb - pa).perp_dot(pc - pa).abs()
            })
            .sum()
    }

    fn layout(s: &[&str], style: FontStyle) -> TextLayout {
        TextLayout { strings: s.iter().map(|s| (*s).to_owned()).collect(), style, ..Default::default() }
    }

    #[test]
    fn every_font_parses_and_has_latin_and_greek() {
        for data in FONTS {
            let f = ttf_parser::Face::parse(data, 0).unwrap();
            for c in ['A', 'z', 'é', 'Ω', '€'] {
                assert!(f.glyph_index(c).is_some(), "{c}");
            }
        }
    }

    #[test]
    fn an_o_has_a_hole() {
        let (p, t) = layout(&["o"], FontStyle::default()).fill();
        let (lo, hi) = bounds(&p);
        let ink = area(&p, &t);
        let bbox = (hi - lo).x * (hi - lo).y;
        assert!(ink > 0.2 * bbox && ink < 0.75 * bbox, "ink {ink} of {bbox}");
        // The centre of the o is empty.
        let c = (lo + hi) * 0.5;
        let inside = t.iter().any(|&[a, b, cc]| {
            let (pa, pb, pc) = (p[a as usize], p[b as usize], p[cc as usize]);
            let s = |u: Vec2, v: Vec2| (v - u).perp_dot(c - u);
            let (d1, d2, d3) = (s(pa, pb), s(pb, pc), s(pc, pa));
            (d1 >= 0.0 && d2 >= 0.0 && d3 >= 0.0) || (d1 <= 0.0 && d2 <= 0.0 && d3 <= 0.0)
        });
        assert!(!inside);
    }

    #[test]
    fn size_spacing_and_justification() {
        let st = FontStyle { size: 2.0, ..Default::default() };
        let (p, _) = layout(&["Hello"], st.clone()).fill();
        let (lo, hi) = bounds(&p);
        assert!(lo.x >= -0.01 && lo.x < 0.3, "BEGIN starts at x = 0: {lo}");
        assert!(lo.y > -0.2 && hi.y > 1.2 && hi.y < 2.0, "baseline at 0, caps about 0.73 em: {lo} {hi}");
        let mid = FontStyle { justify: [Justify::Middle, Justify::Middle], ..st.clone() };
        let (p, _) = layout(&["Hello"], mid).fill();
        let (lo, hi) = bounds(&p);
        assert!((lo.x + hi.x).abs() < 0.3 && (lo.y + hi.y).abs() < 0.6, "{lo} {hi}");
        let end = FontStyle { justify: [Justify::End, Justify::First], ..st.clone() };
        let (p, _) = layout(&["Hello"], end).fill();
        assert!(bounds(&p).1.x <= 0.01 && bounds(&p).1.x > -0.4);
        // Two lines, spacing 1.5: the second baseline 3 units down.
        let two = FontStyle { spacing: 1.5, ..st };
        let (p, _) = layout(&["H", "H"], two).fill();
        let (lo, _) = bounds(&p);
        assert!((lo.y + 3.0).abs() < 0.05, "{lo}");
    }

    #[test]
    fn length_and_max_extent_squeeze_lines() {
        let mut l = layout(&["Wide words"], FontStyle::default());
        let natural = bounds(&l.fill().0).1.x;
        l.length = vec![2.0];
        let w = bounds(&l.fill().0);
        assert!((w.1.x - w.0.x - 2.0).abs() < 0.2, "{w:?}");
        l.length = vec![];
        l.max_extent = natural / 2.0;
        assert!(bounds(&l.fill().0).1.x <= natural / 2.0 + 0.01);
    }

    #[test]
    fn families_styles_and_directions_differ() {
        let w = |st: FontStyle| bounds(&layout(&["iiii"], st).fill().0).1.x;
        let serif = w(FontStyle::default());
        let mono = w(FontStyle { family: Family::Typewriter, ..Default::default() });
        assert!(mono > serif * 1.5, "TYPEWRITER i is as wide as any letter: {mono} vs {serif}");
        let plain = layout(&["I"], FontStyle::default()).fill();
        let italic = layout(&["I"], FontStyle { italic: true, ..Default::default() }).fill();
        assert!(bounds(&italic.0).1.x > bounds(&plain.0).1.x + 0.1, "slanted");
        let rtl = layout(&["abc"], FontStyle { left_to_right: false, ..Default::default() }).fill();
        assert!(bounds(&rtl.0).1.x <= 0.01, "right to left: BEGIN is the right edge");
        let vertical = layout(&["abc"], FontStyle { horizontal: false, ..Default::default() }).fill();
        let (lo, hi) = bounds(&vertical.0);
        assert!(hi.y - lo.y > 2.0 && hi.x - lo.x < 1.0, "a column: {lo} {hi}");
        assert!(hi.y <= 0.05, "top to bottom from y = 0");
    }

    #[test]
    fn fixed_vertices_pad_and_report_overflow() {
        let l = layout(&["Hi"], FontStyle::default());
        let (v, fits) = l.fixed_vertices(1000);
        assert!(fits && v.len() == 3000);
        let (_, fits) = l.fixed_vertices(3);
        assert!(!fits);
    }
}
