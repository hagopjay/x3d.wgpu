//! The NURBS component (19775-1 clause 27), tessellated once at load on the CPU.
//!
//! 🎨 A NURBS curve is a weighted sum of control points, `C(t) = Σ Nᵢ(t)·wᵢ·Pᵢ / Σ Nᵢ(t)·wᵢ`, where the
//! B-spline basis functions `Nᵢ` come from the knot vector by the Cox–de Boor recursion. A surface does the
//! same in two directions. Working in *homogeneous* coordinates (`(w·x, w·y, w·z, w)`) makes the division a
//! single step at the end, and is what lets NURBS draw exact circles and spheres.
//!
//! What is read here, and how:
//! - **Tessellation** (27.2.3): a positive `uTessellation` gives that many segments, 0 gives twice the
//!   control-point count (at least 16), a negative one `|t|` times the count.
//! - **Weights** (27.2.3, x3d-cpp finding NRB-4): `controlPoint` holds homogeneous coordinates, the point
//!   already multiplied by its weight, so `C(t) = Σ Nᵢ(t)·Pᵢ / Σ Nᵢ(t)·wᵢ`. The clause is silent on it, and
//!   FreeWRL, Castle, InstantPlayer, White Dune and X3DOM all read it this way. Weights of 1 are the same
//!   either way. Fewer weights than control points (or a non-positive one) give every point weight 1.
//! - **Knots**: a knot vector of the wrong length (or one that goes backwards) is replaced by the uniform one
//!   clamped on [0, 1], so the curve starts and ends on its end control points. `closed` with matching end
//!   points and no usable knots gives the unclamped uniform vector `i / (n + order - 1)`.
//! - **Normals** come from the surface itself (the cross product of its u and v tangents), so seams of closed
//!   surfaces and poles shade smoothly. The front is the side `∂S/∂u × ∂S/∂v` points to; `ccw='false'` turns it.
//! - **Trimming** (27.4.9): the contours are polygons in (u, v). Grid cells wholly inside them are kept as
//!   quads; the band between the cells and the contours is filled by lyon (even-odd), so the edge follows the
//!   curve and meets the quads without cracks. Without a counter-clockwise outer loop the whole domain is the
//!   outer loop, so a lone clockwise contour cuts a hole.

use glam::{Vec2, Vec3, Vec4};
use lyon_tessellation::math::point;
use lyon_tessellation::path::Path;
use lyon_tessellation::{BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, VertexBuffers};

use crate::scene::{Mesh, Topology, Vertex};

/// The NURBS nodes the loader reads (the support table's rows). NurbsSet is read as a hint and changes nothing.
pub const NURBS_NODES: &[&str] = &[
    "NurbsCurve",
    "NurbsCurve2D",
    "ContourPolyline2D",
    "Contour2D",
    "NurbsPatchSurface",
    "NurbsTrimmedSurface",
    "NurbsSweptSurface",
    "NurbsSwungSurface",
    "NurbsTextureCoordinate",
    "NurbsPositionInterpolator",
    "NurbsOrientationInterpolator",
    "NurbsSurfaceInterpolator",
    "NurbsSet",
];

/// Segments for a tessellation hint of a curve or surface direction with `dim` control points.
pub fn segments(tessellation: i32, dim: usize) -> usize {
    let n = match tessellation {
        t if t > 0 => t as usize,
        0 => (2 * dim).max(16),
        t => t.unsigned_abs() as usize * dim,
    };
    n.clamp(1, 4096)
}

/// Most vertices one tessellated surface may have (512 × 512). A tessellation hint is untrusted input:
/// two 4096s would ask for 16.8 million vertices, gigabytes of mesh.
pub const MAX_GRID: usize = 1 << 18;

/// `u` × `v` segments, scaled down together (keeping their ratio) until the grid fits [`MAX_GRID`].
pub fn fit_grid(u: usize, v: usize) -> (usize, usize) {
    let (u, v) = (u.max(1), v.max(1));
    if (u + 1) * (v + 1) <= MAX_GRID {
        return (u, v);
    }
    let s = (MAX_GRID as f64 / ((u + 1) * (v + 1)) as f64).sqrt();
    (((u as f64 * s) as usize).max(1), ((v as f64 * s) as usize).max(1))
}

/// `keep` points spread evenly over `points`, both ends kept (all of them when there are fewer).
pub fn thin<T: Copy>(points: &[T], keep: usize) -> Vec<T> {
    let keep = keep.max(2);
    if points.len() <= keep {
        return points.to_vec();
    }
    let last = points.len() - 1;
    (0..keep).map(|i| points[i * last / (keep - 1)]).collect()
}

/// A knot vector for `n` control points of `order`: the given one if it fits, else a uniform one.
fn knot_vector(given: &[f32], n: usize, order: usize, periodic: bool) -> Vec<f32> {
    let fits = given.len() == n + order && given.windows(2).all(|w| w[0] <= w[1]) && given[0] < given[n + order - 1];
    if fits {
        return given.to_vec();
    }
    if periodic {
        let last = (n + order - 1) as f32;
        return (0..n + order).map(|i| i as f32 / last).collect();
    }
    let inner = n - order;
    let mut k = vec![0.0; order];
    k.extend((1..=inner).map(|i| i as f32 / (inner + 1) as f32));
    k.extend(std::iter::repeat_n(1.0, order));
    k
}

/// The span `s` with `knots[s] <= t < knots[s + 1]`, for degree `p` and `n` control points.
fn span(knots: &[f32], n: usize, p: usize, t: f32) -> usize {
    if t >= knots[n] {
        // The end of the domain belongs to the last non-empty span.
        let mut s = n - 1;
        while s > p && knots[s] >= knots[n] {
            s -= 1;
        }
        return s;
    }
    if t <= knots[p] {
        let mut s = p;
        while s < n - 1 && knots[s + 1] <= knots[p] {
            s += 1;
        }
        return s;
    }
    let (mut lo, mut hi) = (p, n);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if t < knots[mid] { hi = mid } else { lo = mid }
    }
    lo
}

/// The `p + 1` non-zero basis functions at `t` in span `s` (The NURBS Book, A2.2).
fn basis(knots: &[f32], s: usize, t: f32, p: usize, out: &mut [f32]) {
    let mut left = [0.0f32; 16];
    let mut right = [0.0f32; 16];
    out[0] = 1.0;
    for j in 1..=p {
        left[j] = t - knots[s + 1 - j];
        right[j] = knots[s + j] - t;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let tmp = if denom.abs() > 1e-12 { out[r] / denom } else { 0.0 };
            out[r] = saved + right[r + 1] * tmp;
            saved = left[j - r] * tmp;
        }
        out[j] = saved;
    }
}

/// One parametric direction: knots, degree and control-point count.
#[derive(Debug, Clone, PartialEq)]
struct Dir {
    knots: Vec<f32>,
    p: usize,
    n: usize,
}

impl Dir {
    /// `order` is clamped to 2..=min(n, 16); `None` with fewer than 2 control points.
    fn new(given: &[f32], n: usize, order: i32, periodic: bool) -> Option<Self> {
        if n < 2 {
            return None;
        }
        let order = (order.max(2) as usize).min(n).min(16);
        Some(Self { knots: knot_vector(given, n, order, periodic), p: order - 1, n })
    }
    fn domain(&self) -> (f32, f32) {
        (self.knots[self.p], self.knots[self.n])
    }
    /// The first control point and the weights of the `p + 1` that count at `t`.
    fn at(&self, t: f32, w: &mut [f32; 16]) -> usize {
        let (lo, hi) = self.domain();
        let t = t.clamp(lo, hi);
        let s = span(&self.knots, self.n, self.p, t);
        basis(&self.knots, s, t, self.p, w);
        s - self.p
    }
}

/// Control points as homogeneous coordinates: the point (already times its weight, NRB-4) and the weight.
fn homogeneous(points: &[Vec3], weights: &[f32]) -> Vec<Vec4> {
    let fits = weights.len() >= points.len() && weights.iter().take(points.len()).all(|&w| w > 0.0);
    points.iter().enumerate().map(|(i, p)| p.extend(if fits { weights[i] } else { 1.0 })).collect()
}

fn project(h: Vec4) -> Vec3 {
    if h.w.abs() > 1e-12 { h.truncate() / h.w } else { h.truncate() }
}

/// A NURBS curve (NurbsCurve, NurbsCurve2D with z = 0, the NURBS interpolators).
#[derive(Debug, Clone, PartialEq)]
pub struct Curve {
    pts: Vec<Vec4>,
    dir: Dir,
}

impl Curve {
    pub fn new(points: &[Vec3], weights: &[f32], knots: &[f32], order: i32, closed: bool) -> Option<Self> {
        let periodic = closed && points.len() > 2 && points[0].distance_squared(points[points.len() - 1]) < 1e-10;
        Some(Self { pts: homogeneous(points, weights), dir: Dir::new(knots, points.len(), order, periodic)? })
    }
    pub fn domain(&self) -> (f32, f32) {
        self.dir.domain()
    }
    pub fn eval(&self, t: f32) -> Vec3 {
        let mut w = [0.0; 16];
        let first = self.dir.at(t, &mut w);
        project((0..=self.dir.p).map(|k| self.pts[first + k] * w[k]).sum())
    }
    /// The direction of travel at `t`, from the first knot to the last.
    pub fn tangent(&self, t: f32) -> Vec3 {
        let (lo, hi) = self.domain();
        let h = (hi - lo) * 1e-3;
        let (a, b) = ((t - h).max(lo), (t + h).min(hi));
        (self.eval(b) - self.eval(a)).normalize_or_zero()
    }
    /// `segments + 1` points evenly spaced in the parameter.
    pub fn sample(&self, segments: usize) -> Vec<Vec3> {
        let (lo, hi) = self.domain();
        (0..=segments).map(|i| self.eval(lo + (hi - lo) * i as f32 / segments as f32)).collect()
    }
}

/// A NURBS surface: control points row by row, u varying fastest.
#[derive(Debug, Clone, PartialEq)]
pub struct Surface {
    pts: Vec<Vec4>,
    u: Dir,
    v: Dir,
}

/// A surface's fields as the file gives them.
#[derive(Debug, Clone, Default)]
pub struct SurfaceDesc<'x> {
    pub points: &'x [Vec3],
    pub weights: &'x [f32],
    pub u_dimension: i32,
    pub v_dimension: i32,
    pub u_knot: &'x [f32],
    pub v_knot: &'x [f32],
    pub u_order: i32,
    pub v_order: i32,
    pub u_closed: bool,
    pub v_closed: bool,
}

impl Surface {
    /// `None` when the dimensions are below 2 or don't match the points.
    pub fn new(d: &SurfaceDesc) -> Option<Self> {
        let (nu, nv) = (d.u_dimension.max(0) as usize, d.v_dimension.max(0) as usize);
        if nu * nv != d.points.len() || nu < 2 || nv < 2 {
            return None;
        }
        let p = |i: usize, j: usize| d.points[i + j * nu];
        let u_periodic = d.u_closed && (0..nv).all(|j| p(0, j).distance_squared(p(nu - 1, j)) < 1e-10);
        let v_periodic = d.v_closed && (0..nu).all(|i| p(i, 0).distance_squared(p(i, nv - 1)) < 1e-10);
        Some(Self {
            pts: homogeneous(d.points, d.weights),
            u: Dir::new(d.u_knot, nu, d.u_order, u_periodic)?,
            v: Dir::new(d.v_knot, nv, d.v_order, v_periodic)?,
        })
    }
    pub fn dims(&self) -> (usize, usize) {
        (self.u.n, self.v.n)
    }
    pub fn domain(&self) -> (Vec2, Vec2) {
        let (u0, u1) = self.u.domain();
        let (v0, v1) = self.v.domain();
        (Vec2::new(u0, v0), Vec2::new(u1, v1))
    }
    pub fn eval(&self, u: f32, v: f32) -> Vec3 {
        let (mut wu, mut wv) = ([0.0; 16], [0.0; 16]);
        let (fu, fv) = (self.u.at(u, &mut wu), self.v.at(v, &mut wv));
        let mut h = Vec4::ZERO;
        for (l, &bv) in wv.iter().enumerate().take(self.v.p + 1) {
            let row = (fv + l) * self.u.n;
            for (k, &bu) in wu.iter().enumerate().take(self.u.p + 1) {
                h += self.pts[row + fu + k] * (bu * bv);
            }
        }
        project(h)
    }
    /// The unnormalised normal `∂S/∂u × ∂S/∂v` by central differences (one-sided at the edges); where it
    /// vanishes (a pole) it is taken a little way into the surface.
    pub fn normal(&self, u: f32, v: f32) -> Vec3 {
        let (lo, hi) = self.domain();
        let h = (hi - lo) * 1e-3;
        let at = |u: f32, v: f32| {
            let su = self.eval((u + h.x).min(hi.x), v) - self.eval((u - h.x).max(lo.x), v);
            let sv = self.eval(u, (v + h.y).min(hi.y)) - self.eval(u, (v - h.y).max(lo.y));
            su.cross(sv)
        };
        let n = at(u, v);
        if n.length_squared() > 1e-16 {
            return n;
        }
        let mid = (lo + hi) * 0.5;
        let step = (mid - Vec2::new(u, v)) * 0.01;
        at(u + step.x, v + step.y)
    }
}

/// Everything needed to tessellate one patch.
#[derive(Debug, Clone)]
pub struct Patch {
    pub surface: Surface,
    /// NurbsTextureCoordinate, as a surface whose x and y are (s, t).
    pub tex: Option<Surface>,
    pub u_segments: usize,
    pub v_segments: usize,
    pub ccw: bool,
    /// Trimming loops in (u, v): counter-clockwise keeps the inside, clockwise cuts it out.
    pub trim: Vec<Vec<Vec2>>,
}

fn signed_area(l: &[Vec2]) -> f32 {
    (0..l.len()).map(|i| l[i].perp_dot(l[(i + 1) % l.len()])).sum::<f32>() * 0.5
}

/// Even-odd: inside an odd number of loops.
fn inside(loops: &[Vec<Vec2>], p: Vec2) -> bool {
    let mut odd = false;
    for l in loops {
        for i in 0..l.len() {
            let (a, b) = (l[i], l[(i + 1) % l.len()]);
            if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x) {
                odd = !odd;
            }
        }
    }
    odd
}

impl Patch {
    fn vertex(&self, uv: Vec2) -> Vertex {
        let s = &self.surface;
        let (lo, hi) = s.domain();
        let unit = (uv - lo) / (hi - lo).max(Vec2::splat(1e-12));
        let mut normal = s.normal(uv.x, uv.y).normalize_or(Vec3::Z);
        if !self.ccw {
            normal = -normal;
        }
        let texcoord = match &self.tex {
            Some(t) => {
                let (tlo, thi) = t.domain();
                let q = tlo + unit * (thi - tlo);
                t.eval(q.x, q.y).truncate().extend(0.0)
            }
            None => unit.extend(0.0),
        };
        Vertex {
            position: s.eval(uv.x, uv.y).into(),
            normal: normal.into(),
            color: [1.0; 4],
            texcoord: texcoord.into(),
        }
    }

    /// Triangles over the (trimmed) domain, counter-clockwise from the front.
    pub fn mesh(&self) -> Mesh {
        let (lo, hi) = self.surface.domain();
        let (nu, nv) = (self.u_segments.max(1), self.v_segments.max(1));
        let grid = |i: usize, j: usize| {
            Vec2::new(lo.x + (hi.x - lo.x) * i as f32 / nu as f32, lo.y + (hi.y - lo.y) * j as f32 / nv as f32)
        };
        // The trimming loops, with the domain as the outer loop when the file gives none.
        let mut loops: Vec<Vec<Vec2>> = self.trim.iter().filter(|l| l.len() >= 3).cloned().collect();
        let trimmed = !loops.is_empty();
        if trimmed && !loops.iter().any(|l| signed_area(l) > 0.0) {
            loops.push(vec![lo, Vec2::new(hi.x, lo.y), hi, Vec2::new(lo.x, hi.y)]);
        }

        // Which grid cells are kept whole: every corner inside, and no contour point in them.
        let mut keep = vec![true; nu * nv];
        if trimmed {
            let corner: Vec<bool> =
                (0..=nv).flat_map(|j| (0..=nu).map(move |i| (i, j))).map(|(i, j)| inside(&loops, grid(i, j))).collect();
            let c = |i: usize, j: usize| corner[i + j * (nu + 1)];
            for j in 0..nv {
                for i in 0..nu {
                    keep[i + j * nu] = c(i, j) && c(i + 1, j) && c(i, j + 1) && c(i + 1, j + 1);
                }
            }
            let size = (hi - lo) / Vec2::new(nu as f32, nv as f32);
            for p in loops.iter().flatten() {
                let q = ((*p - lo) / size).floor();
                let (i, j) = (q.x.clamp(0.0, (nu - 1) as f32) as usize, q.y.clamp(0.0, (nv - 1) as f32) as usize);
                keep[i + j * nu] = false;
                // A point on a grid line touches the neighbours too.
                for (di, dj) in [(-1i32, 0i32), (0, -1), (-1, -1)] {
                    let (a, b) = (i as i32 + di, j as i32 + dj);
                    if a >= 0 && b >= 0 {
                        let g = grid((a + 1) as usize, (b + 1) as usize);
                        if (p.x - g.x).abs() < size.x * 1e-3 || (p.y - g.y).abs() < size.y * 1e-3 {
                            keep[a as usize + b as usize * nu] = false;
                        }
                    }
                }
            }
        }

        let mut vertices = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut corner_ids = vec![u32::MAX; (nu + 1) * (nv + 1)];
        let mut corner = |i: usize, j: usize, vertices: &mut Vec<Vertex>| {
            let slot = &mut corner_ids[i + j * (nu + 1)];
            if *slot == u32::MAX {
                *slot = vertices.len() as u32;
                vertices.push(self.vertex(grid(i, j)));
            }
            *slot
        };
        for j in 0..nv {
            for i in 0..nu {
                if keep[i + j * nu] {
                    let a = corner(i, j, &mut vertices);
                    let b = corner(i + 1, j, &mut vertices);
                    let c = corner(i + 1, j + 1, &mut vertices);
                    let d = corner(i, j + 1, &mut vertices);
                    indices.extend([a, b, c, a, c, d]);
                }
            }
        }

        if trimmed {
            // The band: the contours, minus the outline of the kept cells, filled even-odd.
            let mut builder = Path::builder();
            for l in &loops {
                builder.begin(point(l[0].x, l[0].y));
                for p in &l[1..] {
                    builder.line_to(point(p.x, p.y));
                }
                builder.end(true);
            }
            for l in outline(&keep, nu, nv) {
                let g = grid(l[0].0, l[0].1);
                builder.begin(point(g.x, g.y));
                for &(i, j) in &l[1..] {
                    let g = grid(i, j);
                    builder.line_to(point(g.x, g.y));
                }
                builder.end(true);
            }
            let path = builder.build();
            let mut buffers: VertexBuffers<Vec2, u32> = VertexBuffers::new();
            let tolerance = ((hi - lo).min_element() * 1e-4).max(1e-6);
            let options = FillOptions::tolerance(tolerance).with_fill_rule(FillRule::EvenOdd);
            let filled = FillTessellator::new().tessellate_path(
                &path,
                &options,
                &mut BuffersBuilder::new(&mut buffers, |v: FillVertex| Vec2::new(v.position().x, v.position().y)),
            );
            if filled.is_ok() {
                let base = vertices.len() as u32;
                vertices.extend(buffers.vertices.iter().map(|&uv| self.vertex(uv)));
                for t in buffers.indices.chunks_exact(3) {
                    let [a, b, c] = [t[0], t[1], t[2]].map(|k| buffers.vertices[k as usize]);
                    let tri = if (b - a).perp_dot(c - a) >= 0.0 { [t[0], t[1], t[2]] } else { [t[0], t[2], t[1]] };
                    indices.extend(tri.map(|k| base + k));
                }
            }
        }
        if !self.ccw {
            for t in indices.chunks_exact_mut(3) {
                t.swap(1, 2);
            }
        }
        let mut mesh = Mesh::new(Topology::Triangles, vertices, indices);
        mesh.weld();
        mesh
    }
}

/// The outline of the kept cells as closed loops of grid corners, each kept cell counter-clockwise.
fn outline(keep: &[bool], nu: usize, nv: usize) -> Vec<Vec<(usize, usize)>> {
    use std::collections::HashMap;
    let kept = |i: i64, j: i64| {
        i >= 0 && j >= 0 && (i as usize) < nu && (j as usize) < nv && keep[i as usize + j as usize * nu]
    };
    let mut next: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::new();
    for j in 0..nv {
        for i in 0..nu {
            if !keep[i + j * nu] {
                continue;
            }
            let (a, b) = (i as i64, j as i64);
            // Bottom, right, top, left edges, where the neighbour across is not kept.
            if !kept(a, b - 1) {
                next.entry((i, j)).or_default().push((i + 1, j));
            }
            if !kept(a + 1, b) {
                next.entry((i + 1, j)).or_default().push((i + 1, j + 1));
            }
            if !kept(a, b + 1) {
                next.entry((i + 1, j + 1)).or_default().push((i, j + 1));
            }
            if !kept(a - 1, b) {
                next.entry((i, j + 1)).or_default().push((i, j));
            }
        }
    }
    let mut loops = Vec::new();
    let mut starts: Vec<(usize, usize)> = next.keys().copied().collect();
    starts.sort_unstable();
    for s in starts {
        while next.get(&s).is_some_and(|v| !v.is_empty()) {
            let mut l = vec![s];
            let mut at = s;
            while let Some(to) = next.get_mut(&at).and_then(Vec::pop) {
                if to == s {
                    break;
                }
                l.push(to);
                at = to;
            }
            if l.len() >= 3 {
                loops.push(l);
            }
        }
    }
    loops
}

/// A NurbsSwungSurface's points (27.4.11): the profile (in y-z, its first coordinate the distance from the
/// axis) carried round the trajectory (in x-z). Rows follow the trajectory, columns the profile.
pub fn swung(profile: &[Vec2], trajectory: &[Vec2]) -> Vec<Vec3> {
    trajectory.iter().flat_map(|t| profile.iter().map(move |p| Vec3::new(t.x * p.x, p.y, t.y * p.x))).collect()
}

// ------------------------------------------------------------------ exact (f64) evaluation
//
// The NURBS interpolators (27.4.5, 27.4.7, 27.4.9) evaluate their curve or surface at each `set_fraction`,
// in f64, with derivatives from the basis itself (no differences). Their fields can change at run time.

/// The knot vector that applies: the given one if it is usable (27.2.3: `m + order` non-decreasing values,
/// no interior run longer than `order - 1`, end runs at most `order`, a non-empty domain); the uniform one
/// clamped on [0, 1] when it has the wrong length; `None` (undefined) for a usable-length vector that breaks
/// those rules.
pub fn knots_f64(given: &[f64], m: usize, order: usize) -> Option<Vec<f64>> {
    if given.len() != m + order {
        let inner = m.checked_sub(order)?;
        let mut k = vec![0.0; order];
        k.extend((1..=inner).map(|i| i as f64 / (inner + 1) as f64));
        k.extend(std::iter::repeat_n(1.0, order));
        return Some(k);
    }
    if given.windows(2).any(|w| w[1] < w[0]) {
        return None;
    }
    let mut i = 0;
    while i < given.len() {
        let mut j = i;
        while j + 1 < given.len() && given[j + 1] == given[i] {
            j += 1;
        }
        let run = j - i + 1;
        let end = i == 0 || j + 1 == given.len();
        if run > if end { order } else { order - 1 } {
            return None;
        }
        i = j + 1;
    }
    (given[order - 1] < given[m]).then(|| given.to_vec())
}

/// The non-empty span `[U[i], U[i+1])` holding `u`, `i` in `p..m`; with `left`, the span `(U[i], U[i+1]]`
/// (a derivative from below). Past the ends: the first or last span.
fn span_f64(u_knots: &[f64], m: usize, p: usize, u: f64, left: bool) -> usize {
    let spans = (p..m).filter(|&i| u_knots[i] < u_knots[i + 1]);
    let hit = if left {
        spans.clone().find(|&i| u_knots[i] < u && u <= u_knots[i + 1]).or_else(|| spans.clone().next())
    } else {
        spans.clone().find(|&i| u_knots[i] <= u && u < u_knots[i + 1]).or_else(|| spans.clone().next_back())
    };
    hit.unwrap_or(p)
}

/// All `m` degree-`p` basis values at `u` and their derivatives (Cox–de Boor seeded on span `s`).
fn basis_f64(u_knots: &[f64], p: usize, s: usize, u: f64) -> (Vec<f64>, Vec<f64>) {
    let count = u_knots.len() - 1;
    let mut n: Vec<f64> = (0..count).map(|j| if j == s { 1.0 } else { 0.0 }).collect();
    let mut lower = n.clone();
    for d in 1..=p {
        lower = n;
        n = (0..count - d)
            .map(|j| {
                let mut value = 0.0;
                let den = u_knots[j + d] - u_knots[j];
                if den != 0.0 {
                    value += (u - u_knots[j]) / den * lower[j];
                }
                let den = u_knots[j + d + 1] - u_knots[j + 1];
                if den != 0.0 {
                    value += (u_knots[j + d + 1] - u) / den * lower[j + 1];
                }
                value
            })
            .collect();
    }
    let dn = (0..n.len())
        .map(|j| {
            if p == 0 {
                return 0.0;
            }
            let mut value = 0.0;
            let den = u_knots[j + p] - u_knots[j];
            if den != 0.0 {
                value += p as f64 / den * lower[j];
            }
            let den = u_knots[j + p + 1] - u_knots[j + 1];
            if den != 0.0 {
                value -= p as f64 / den * lower[j + 1];
            }
            value
        })
        .collect();
    (n, dn)
}

/// The weights that apply to `m` control points: the given ones, or all 1 when there are fewer.
/// `None` (undefined) with more weights than points.
fn weights_f64(given: &[f64], m: usize) -> Option<Vec<f64>> {
    match given.len().cmp(&m) {
        std::cmp::Ordering::Greater => None,
        std::cmp::Ordering::Equal => Some(given.to_vec()),
        std::cmp::Ordering::Less => Some(vec![1.0; m]),
    }
}

/// `set_fraction` moved into the domain `[U[p], U[m]]`, and snapped onto a knot it names to within one f32
/// step (a fraction is an SFFloat, the knots doubles).
fn domain_u(u_knots: &[f64], m: usize, p: usize, u: f64) -> f64 {
    let u = u.clamp(u_knots[p], u_knots[m]);
    let ulp =
        |x: f64| if x == 0.0 { f64::from(f32::MIN_POSITIVE) } else { 2f64.powi(x.abs().log2().floor() as i32 - 23) };
    u_knots[p..=m].iter().copied().find(|&t| (u - t).abs() <= ulp(t)).unwrap_or(u)
}

/// A NURBS interpolator's curve (NurbsPositionInterpolator, NurbsOrientationInterpolator), as its fields
/// stand now.
#[derive(Debug, Clone, PartialEq)]
pub struct CurveEval {
    pub points: Vec<glam::DVec3>,
    pub weight: Vec<f64>,
    pub knot: Vec<f64>,
    pub order: i32,
}

impl CurveEval {
    /// The knots, weights and degree that apply, or `None` where 27.2.3 leaves the curve undefined.
    fn setup(&self) -> Option<(Vec<f64>, Vec<f64>, usize)> {
        let m = self.points.len();
        let order = usize::try_from(self.order).ok().filter(|&o| o >= 2 && o <= m)?;
        Some((knots_f64(&self.knot, m, order)?, weights_f64(&self.weight, m)?, order - 1))
    }

    fn at(&self, u_knots: &[f64], w: &[f64], p: usize, u: f64, left: bool) -> (glam::DVec3, glam::DVec3) {
        let m = self.points.len();
        let (n, dn) = basis_f64(u_knots, p, span_f64(u_knots, m, p, u, left), u);
        let (mut a, mut da, mut ww, mut dw) = (glam::DVec3::ZERO, glam::DVec3::ZERO, 0.0, 0.0);
        for i in 0..m {
            a += self.points[i] * n[i];
            da += self.points[i] * dn[i];
            ww += w[i] * n[i];
            dw += w[i] * dn[i];
        }
        let c = a / ww;
        (c, (da - c * dw) / ww)
    }

    /// The point at `fraction` (27.4.7), clamped into the knot domain.
    pub fn point(&self, fraction: f64) -> Option<glam::DVec3> {
        let (u_knots, w, p) = self.setup()?;
        let u = domain_u(&u_knots, self.points.len(), p, fraction);
        Some(self.at(&u_knots, &w, p, u, false).0).filter(|c| c.is_finite())
    }

    /// The unit tangent at `fraction`, towards the last knot (27.4.5): the derivative from above, except at
    /// the domain's end, which has only one from below.
    pub fn tangent(&self, fraction: f64) -> Option<glam::DVec3> {
        let (u_knots, w, p) = self.setup()?;
        let m = self.points.len();
        let u = domain_u(&u_knots, m, p, fraction);
        let d = self.at(&u_knots, &w, p, u, u == u_knots[m]).1;
        let scale = self.points.iter().fold(1.0f64, |s, q| s.max(q.abs().max_element()));
        (d.length() > 1e-9 * scale).then(|| d.normalize())
    }
}

/// A NurbsSurfaceInterpolator's surface, as its fields stand now: `P[i, j] = points[i + j * nu]`.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceEval {
    pub points: Vec<glam::DVec3>,
    pub weight: Vec<f64>,
    pub nu: i32,
    pub nv: i32,
    pub u_knot: Vec<f64>,
    pub v_knot: Vec<f64>,
    pub u_order: i32,
    pub v_order: i32,
}

impl SurfaceEval {
    /// `S(u, v)` and the unit normal `∂S/∂u × ∂S/∂v` (27.4.9), or `None` where 27.2.3 leaves the surface
    /// undefined. The normal is `None` where the cross product vanishes.
    pub fn at(&self, f: Vec2) -> Option<(glam::DVec3, Option<glam::DVec3>)> {
        let (nu, nv) = (usize::try_from(self.nu).ok()?, usize::try_from(self.nv).ok()?);
        let m = self.points.len();
        let uo = usize::try_from(self.u_order).ok().filter(|&o| o >= 2 && o <= nu)?;
        let vo = usize::try_from(self.v_order).ok().filter(|&o| o >= 2 && o <= nv)?;
        if nu * nv != m {
            return None;
        }
        let (uk, vk, w) =
            (knots_f64(&self.u_knot, nu, uo)?, knots_f64(&self.v_knot, nv, vo)?, weights_f64(&self.weight, m)?);
        let (pu, pv) = (uo - 1, vo - 1);
        let u = domain_u(&uk, nu, pu, f64::from(f.x));
        let v = domain_u(&vk, nv, pv, f64::from(f.y));
        let (bu, dbu) = basis_f64(&uk, pu, span_f64(&uk, nu, pu, u, false), u);
        let (bv, dbv) = basis_f64(&vk, pv, span_f64(&vk, nv, pv, v, false), v);
        let (mut a, mut au, mut av) = (glam::DVec3::ZERO, glam::DVec3::ZERO, glam::DVec3::ZERO);
        let (mut ww, mut wu, mut wv) = (0.0, 0.0, 0.0);
        for j in 0..nv {
            for i in 0..nu {
                let (q, wt) = (self.points[i + j * nu], w[i + j * nu]);
                let (b, b_u, b_v) = (bu[i] * bv[j], dbu[i] * bv[j], bu[i] * dbv[j]);
                a += q * b;
                au += q * b_u;
                av += q * b_v;
                ww += wt * b;
                wu += wt * b_u;
                wv += wt * b_v;
            }
        }
        let s = a / ww;
        let (su, sv) = ((au - s * wu) / ww, (av - s * wv) / ww);
        let n = su.cross(sv);
        let scale = self.points.iter().fold(1.0f64, |x, q| x.max(q.abs().max_element()));
        s.is_finite().then_some((s, (n.length() > 1e-9 * scale * scale).then(|| n.normalize())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huge_tessellation_hints_are_scaled_to_a_bounded_grid() {
        let (u, v) = fit_grid(segments(4096, 2), segments(4096, 2));
        assert!((u + 1) * (v + 1) <= MAX_GRID && u == v && u > 400);
        let (u, v) = fit_grid(4096, 16);
        assert!((u + 1) * (v + 1) <= MAX_GRID && u > 8 * v);
        assert_eq!(fit_grid(32, 16), (32, 16));
        let t = thin(&(0..=100).collect::<Vec<_>>(), 5);
        assert_eq!(t, vec![0, 25, 50, 75, 100]);
        assert_eq!(thin(&[1, 2, 3], 5), vec![1, 2, 3]);
    }

    /// A quarter circle as a rational quadratic: weight √½ on the corner.
    #[test]
    fn rational_quarter_circle_is_round() {
        let c = Curve::new(
            // Homogeneous (NRB-4): the corner (1, 1) times its weight √½.
            &[Vec3::X, Vec3::new(1.0, 1.0, 0.0) * 0.5f32.sqrt(), Vec3::Y],
            &[1.0, 0.5f32.sqrt(), 1.0],
            &[0., 0., 0., 1., 1., 1.],
            3,
            false,
        )
        .unwrap();
        for p in c.sample(32) {
            assert!((p.length() - 1.0).abs() < 1e-5, "{p}");
        }
        assert!(c.eval(0.0).abs_diff_eq(Vec3::X, 1e-6) && c.eval(1.0).abs_diff_eq(Vec3::Y, 1e-6));
    }

    #[test]
    fn bad_knots_become_clamped_uniform() {
        let pts = [Vec3::ZERO, Vec3::X, Vec3::new(2.0, 1.0, 0.0), Vec3::new(3.0, 0.0, 0.0)];
        let c = Curve::new(&pts, &[], &[1.0, 2.0], 3, false).unwrap();
        assert!(c.eval(c.domain().0).abs_diff_eq(pts[0], 1e-6));
        assert!(c.eval(c.domain().1).abs_diff_eq(pts[3], 1e-6));
    }

    #[test]
    fn a_trimmed_hole_removes_area() {
        let pts: Vec<Vec3> = (0..3).flat_map(|j| (0..3).map(move |i| Vec3::new(i as f32, j as f32, 0.0))).collect();
        let d =
            SurfaceDesc { points: &pts, u_dimension: 3, v_dimension: 3, u_order: 2, v_order: 2, ..Default::default() };
        let surface = Surface::new(&d).unwrap();
        let area = |m: &Mesh| -> f32 {
            m.indices
                .chunks_exact(3)
                .map(|t| {
                    let p = [t[0], t[1], t[2]].map(|k| Vec3::from(m.vertices[k as usize].position));
                    (p[1] - p[0]).cross(p[2] - p[0]).z * 0.5
                })
                .sum()
        };
        let whole =
            Patch { surface: surface.clone(), tex: None, u_segments: 16, v_segments: 16, ccw: true, trim: vec![] }
                .mesh();
        assert!((area(&whole) - 4.0).abs() < 1e-3, "{}", area(&whole));
        // A clockwise square hole, half the domain wide, in parameter space (default knots: domain 0..1).
        let hole = vec![Vec2::new(0.25, 0.25), Vec2::new(0.25, 0.75), Vec2::new(0.75, 0.75), Vec2::new(0.75, 0.25)];
        let cut = Patch { surface, tex: None, u_segments: 16, v_segments: 16, ccw: true, trim: vec![hole] }.mesh();
        assert!((area(&cut) - 3.0).abs() < 1e-3, "{}", area(&cut));
        assert!(cut.indices.chunks_exact(3).all(|t| {
            let p = [t[0], t[1], t[2]].map(|k| Vec3::from(cut.vertices[k as usize].position));
            (p[1] - p[0]).cross(p[2] - p[0]).z >= -1e-7
        }));
    }
}
