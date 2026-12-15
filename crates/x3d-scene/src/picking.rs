//! The Picking component (19775-1 clause 38): LinePickSensor, PointPickSensor, PrimitivePickSensor,
//! VolumePickSensor and PickableGroup.
//!
//! 🎨 A pick sensor carries its own *picking geometry* (lines, points or a primitive, in the space of the group it
//! sits in) and a list of *pick targets* (nodes of the scene). Every cascade, while it is enabled, it tests its
//! geometry against the targets' shapes where they are now, in world space, and reports what it touches. That
//! is how a scene asks "is the probe touching the wall?" without any physics: a laser (LinePickSensor) finds
//! where it hits, a swarm of points (PointPickSensor) finds which are inside something, a bumper
//! (PrimitivePickSensor) finds whether it overlaps.
//!
//! - `intersectionType` `BOUNDS` tests against each target shape's bounding box; `GEOMETRY` against its
//!   triangles (a line hits a triangle; a point is inside when a ray from it crosses the surface an odd number
//!   of times, so the target should be closed; a primitive overlaps when a target vertex, or the point of a
//!   target triangle nearest the primitive's centre, is inside it, or its centre is inside the target: exact for
//!   a Sphere, close for the others). A VolumePickSensor is a primitive one whose volume is any closed geometry:
//!   a Box, Sphere, Cylinder or Cone is tested as a PrimitivePickSensor's; any other closed mesh by the same
//!   tests with "inside" decided by ray parity, plus target edges that cross its surface (so a thin wall through
//!   it counts with no vertex inside).
//! - `sortOrder` `CLOSEST` (the default) keeps the hit nearest the start of the line, `ANY` the first found, `ALL`
//!   every hit, `ALL_SORTED` every hit nearest first.
//! - PickableGroup `pickable='false'` hides what is under it from every pick sensor; its `objectType` is matched
//!   against the sensor's by `matchCriterion` (MATCH_ANY, MATCH_EVERY, MATCH_ONLY_ONE); "ALL" matches
//!   everything and "NONE" nothing. Both are read at load.
//! - Outputs: `isActive`; `pickedPoint` (all three sensors but the primitive's) and, for lines, `pickedNormal` and
//!   `pickedTextureCoordinate`, in the sensor's own space. `pickedGeometry` (an MFNode) is not sent.

use glam::{Mat4, Vec3};

use crate::scene::{Draw, Topology};

/// The pick sensors this renderer runs.
pub const PICK_SENSORS: &[&str] = &["LinePickSensor", "PointPickSensor", "PrimitivePickSensor", "VolumePickSensor"];

/// The most (target triangle × volume triangle) pairs the edge-crossing test of a VolumePickSensor tries in one
/// cascade, per target; past it only the vertex and centre tests run.
pub const MAX_VOLUME_PAIRS: usize = 1 << 22;

/// The picking geometry, in the sensor's space.
#[derive(Debug, Clone, PartialEq)]
pub enum PickShape {
    Segments(Vec<(Vec3, Vec3)>),
    Points(Vec<Vec3>),
    /// Half-extents.
    Box(Vec3),
    Sphere(f32),
    /// Centred on the origin along Y, like X3D's Cylinder and Cone.
    Cylinder {
        radius: f32,
        height: f32,
    },
    Cone {
        radius: f32,
        height: f32,
    },
    /// A VolumePickSensor's closed mesh: its triangles and their bounds.
    Volume {
        triangles: Vec<[Vec3; 3]>,
        bounds: crate::scene::Aabb,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortOrder {
    Closest,
    Any,
    All,
    AllSorted,
}

impl SortOrder {
    pub fn parse(s: &str) -> Self {
        match s {
            "ANY" => Self::Any,
            "ALL" => Self::All,
            "ALL_SORTED" => Self::AllSorted,
            _ => Self::Closest,
        }
    }
}

/// Does a sensor with `sensor` object types pick a shape with `target` types, by `criterion`?
pub fn types_match(sensor: &[String], target: &[String], criterion: &str) -> bool {
    let has = |v: &[String], s: &str| v.iter().any(|t| t == s);
    if has(sensor, "NONE") || has(target, "NONE") {
        return false;
    }
    if has(sensor, "ALL") || has(target, "ALL") {
        return true;
    }
    let common = sensor.iter().filter(|s| target.contains(s)).count();
    match criterion {
        "MATCH_EVERY" => common == sensor.len(),
        "MATCH_ONLY_ONE" => common == 1,
        _ => common > 0,
    }
}

/// One hit: how far along the picking geometry (for sorting), and where, in world space.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Hit {
    /// The target draw it lies on (ANY and CLOSEST keep one target's hits, 38.4.1).
    target: u32,
    order: f32,
    point: Vec3,
    normal: Vec3,
    texcoord: Vec3,
}

/// A LinePickSensor, PointPickSensor, PrimitivePickSensor or VolumePickSensor.
#[derive(Debug, Clone, PartialEq)]
pub struct PickSensor {
    /// The transform node it sits in: its geometry and its outputs are in that space.
    pub node: u32,
    pub shape: PickShape,
    /// `intersectionType` GEOMETRY (else BOUNDS).
    pub geometry: bool,
    pub sort: SortOrder,
    pub enabled: bool,
    /// The draws (indices into [`crate::Scene::draws`]) its targets became, pickable and matching.
    pub targets: Vec<u32>,
    pub active: bool,
    /// What it picks now, in its own space: points, and (for lines) normals.
    pub picked: Vec<Vec3>,
    pub normals: Vec<Vec3>,
}

/// Möller–Trumbore: where segment `a`→`b` crosses triangle `p` (its parameter along the segment and the
/// barycentric weights of `p[1]` and `p[2]`), either side.
fn segment_triangle(a: Vec3, b: Vec3, p: [Vec3; 3]) -> Option<(f32, f32, f32)> {
    let d = b - a;
    let (e1, e2) = (p[1] - p[0], p[2] - p[0]);
    let h = d.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-12 {
        return None;
    }
    let s = a - p[0];
    let u = s.dot(h) / det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = d.dot(q) / det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) / det;
    (0.0..=1.0).contains(&t).then_some((t, u, v))
}

/// Where segment `a`→`b` enters box `lo`..`hi` (its parameter), if it does.
fn segment_box(a: Vec3, b: Vec3, lo: Vec3, hi: Vec3) -> Option<f32> {
    let d = b - a;
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for k in 0..3 {
        if d[k].abs() < 1e-12 {
            if a[k] < lo[k] || a[k] > hi[k] {
                return None;
            }
            continue;
        }
        let (mut near, mut far) = ((lo[k] - a[k]) / d[k], (hi[k] - a[k]) / d[k]);
        if near > far {
            std::mem::swap(&mut near, &mut far);
        }
        t0 = t0.max(near);
        t1 = t1.min(far);
        if t0 > t1 {
            return None;
        }
    }
    Some(t0)
}

/// The world-space triangles of a draw.
fn triangles(d: &Draw) -> impl Iterator<Item = ([Vec3; 3], [u32; 3])> + '_ {
    let m = d.transform;
    let mesh = &d.mesh;
    let tris = if mesh.topology == Topology::Triangles { mesh.indices.chunks_exact(3) } else { [].chunks_exact(3) };
    tris.map(move |t| {
        let i = [t[0], t[1], t[2]];
        (i.map(|k| m.transform_point3(Vec3::from(mesh.vertices[k as usize].position))), i)
    })
}

/// The point of triangle `t` nearest `p` (Ericson, Real-Time Collision Detection 5.1.5).
fn closest_on_triangle(p: Vec3, [a, b, c]: [Vec3; 3]) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

/// Inside a closed surface: a ray along a skewed direction crosses it an odd number of times.
const PARITY_RAY: Vec3 = Vec3::new(0.577_215_7, 0.211_324_9, 0.788_675_1);

fn inside_mesh(d: &Draw, p: Vec3, reach: f32) -> bool {
    let far = p + PARITY_RAY.normalize() * reach;
    triangles(d).filter(|(t, _)| segment_triangle(p, far, *t).is_some()).count() % 2 == 1
}

impl PickSensor {
    pub fn new(node: u32, shape: PickShape, geometry: bool, sort: SortOrder, enabled: bool) -> Self {
        Self {
            node,
            shape,
            geometry,
            sort,
            enabled,
            targets: Vec::new(),
            active: false,
            picked: Vec::new(),
            normals: Vec::new(),
        }
    }

    pub(crate) fn receive(
        &mut self,
        field: &str,
        v: crate::runtime::Value,
    ) -> Vec<(&'static str, crate::runtime::Value)> {
        if field == "enabled"
            && let Some(x) = v.boolean()
        {
            // Not evaluated while disabled; the next frame's evaluation reports it inactive (38.2.2).
            self.enabled = x;
        }
        Vec::new()
    }

    /// Is world point `p` inside the primitive whose world matrix is `m`?
    fn in_primitive(&self, inv: &Mat4, p: Vec3) -> bool {
        let q = inv.transform_point3(p);
        match &self.shape {
            PickShape::Volume { triangles, bounds } => {
                let in_box = (q - bounds.min).cmpge(Vec3::ZERO).all() && (bounds.max - q).cmpge(Vec3::ZERO).all();
                let far = q + PARITY_RAY.normalize() * ((bounds.max - bounds.min).length() * 2.0 + 1.0);
                in_box && triangles.iter().filter(|t| segment_triangle(q, far, **t).is_some()).count() % 2 == 1
            }
            &PickShape::Box(h) => (q.abs() - h).cmple(Vec3::ZERO).all(),
            &PickShape::Sphere(r) => q.length_squared() <= r * r,
            &PickShape::Cylinder { radius, height } => {
                q.y.abs() <= height * 0.5 && q.x * q.x + q.z * q.z <= radius * radius
            }
            &PickShape::Cone { radius, height } => {
                // Apex at +h/2, base of `radius` at −h/2.
                let f = 0.5 - q.y / height.max(1e-12);
                (0.0..=1.0).contains(&f) && (q.x * q.x + q.z * q.z).sqrt() <= radius * f
            }
            PickShape::Segments(_) | PickShape::Points(_) => false,
        }
    }

    /// The primitive's or volume's bounds in its own space.
    fn local_bounds(&self) -> crate::scene::Aabb {
        let h = match self.shape {
            PickShape::Volume { bounds, .. } => return bounds,
            PickShape::Box(h) => h,
            PickShape::Sphere(r) => Vec3::splat(r),
            PickShape::Cylinder { radius, height } | PickShape::Cone { radius, height } => {
                Vec3::new(radius, height * 0.5, radius)
            }
            PickShape::Segments(_) | PickShape::Points(_) => Vec3::ZERO,
        };
        crate::scene::Aabb { min: -h, max: h }
    }

    fn hits(&self, draws: &[Draw], world: Mat4) -> Vec<Hit> {
        let mut hits = Vec::new();
        let targets =
            || self.targets.iter().filter_map(|&i| draws.get(i as usize).filter(|d| d.unpickable == 0).map(|d| (i, d)));
        let normal_matrix = |d: &Draw| d.transform.inverse().transpose();
        match &self.shape {
            PickShape::Segments(segs) => {
                let mut along = 0.0;
                for &(a, b) in segs {
                    let (a, b) = (world.transform_point3(a), world.transform_point3(b));
                    let len = a.distance(b);
                    for (target, d) in targets() {
                        let bounds = d.world_bounds();
                        let Some(t_box) = segment_box(a, b, bounds.min, bounds.max) else { continue };
                        if !self.geometry {
                            hits.push(Hit {
                                target,
                                order: along + t_box * len,
                                point: a.lerp(b, t_box),
                                normal: (a - b).normalize_or_zero(),
                                texcoord: Vec3::ZERO,
                            });
                            continue;
                        }
                        let nm = normal_matrix(d);
                        let mut seen: Vec<f32> = Vec::new();
                        for (p, i) in triangles(d) {
                            let Some((t, u, v)) = segment_triangle(a, b, p) else { continue };
                            // Through a shared edge or corner: one hit, not one per triangle.
                            if seen.iter().any(|s| (s - t).abs() < 1e-6) {
                                continue;
                            }
                            seen.push(t);
                            let vert = |k: usize| &d.mesh.vertices[i[k] as usize];
                            let w = [1.0 - u - v, u, v];
                            let n: Vec3 = (0..3).map(|k| Vec3::from(vert(k).normal) * w[k]).sum();
                            let tc: Vec3 = (0..3).map(|k| Vec3::from(vert(k).texcoord) * w[k]).sum();
                            let normal = nm
                                .transform_vector3(n)
                                .normalize_or((p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero());
                            hits.push(Hit {
                                target,
                                order: along + t * len,
                                point: a.lerp(b, t),
                                normal,
                                texcoord: tc,
                            });
                        }
                    }
                    along += len;
                }
            }
            PickShape::Points(points) => {
                for (k, &p) in points.iter().enumerate() {
                    let p = world.transform_point3(p);
                    // A point inside several targets is reported once (38.4.3), with the first.
                    let inside = targets().find(|(_, d)| {
                        let b = d.world_bounds();
                        let in_box = (p - b.min).cmpge(Vec3::ZERO).all() && (b.max - p).cmpge(Vec3::ZERO).all();
                        in_box && (!self.geometry || inside_mesh(d, p, (b.max - b.min).length() * 2.0 + 1.0))
                    });
                    if let Some((target, _)) = inside {
                        hits.push(Hit { target, order: k as f32, point: p, normal: Vec3::ZERO, texcoord: Vec3::ZERO });
                    }
                }
            }
            _ => {
                let inv = world.inverse();
                let local = self.local_bounds();
                let own = local.transformed(&world);
                let centre = world.transform_point3(local.center());
                // A volume's own triangles in world space, for the edge test.
                let surface: Vec<[Vec3; 3]> = match &self.shape {
                    PickShape::Volume { triangles, .. } => {
                        triangles.iter().map(|t| t.map(|v| world.transform_point3(v))).collect()
                    }
                    _ => Vec::new(),
                };
                for (target, d) in targets() {
                    let b = d.world_bounds();
                    let overlap = own.min.cmple(b.max).all() && b.min.cmple(own.max).all();
                    if !overlap {
                        continue;
                    }
                    let hit = !self.geometry
                        || triangles(d).any(|(p, _)| {
                            p.iter().any(|&v| self.in_primitive(&inv, v))
                                || self.in_primitive(&inv, closest_on_triangle(centre, p))
                        })
                        // The target encloses the primitive: its centre (a volume's centre may lie outside it, as
                        // a ring's does, so a volume asks about one of its own corners instead).
                        || inside_mesh(d, surface.first().map_or(centre, |t| t[0]), (b.max - b.min).length() * 2.0 + 1.0)
                        || !surface.is_empty() && {
                            // A target edge through the volume's surface (a thin wall with no vertex inside).
                            let count = triangles(d).take(MAX_VOLUME_PAIRS / surface.len() + 1).count();
                            count * surface.len() <= MAX_VOLUME_PAIRS
                                && triangles(d).any(|(p, _)| {
                                    (0..3).any(|k| {
                                        surface.iter().any(|s| segment_triangle(p[k], p[(k + 1) % 3], *s).is_some())
                                    })
                                })
                        };
                    if hit {
                        hits.push(Hit {
                            target,
                            order: centre.distance(b.center()),
                            point: centre,
                            normal: Vec3::ZERO,
                            texcoord: Vec3::ZERO,
                        });
                    }
                }
            }
        }
        // 38.3.2 / 38.4.1, as x3d-cpp's oracle reads them: sorting is by *object* (so pickedPoint follows
        // pickedGeometry). ANY: the first object found; CLOSEST: the one whose first hit is nearest;
        // ALL: every object, in any order; ALL_SORTED: every object by its first hit. Each object's hits
        // are listed together, nearest the start first.
        let group = |hits: &mut Vec<Hit>, sort_objects: bool| {
            if sort_objects {
                hits.sort_by(|a, b| a.order.total_cmp(&b.order));
            }
            let mut rank: Vec<u32> = Vec::new();
            for h in hits.iter() {
                if !rank.contains(&h.target) {
                    rank.push(h.target);
                }
            }
            let at = |t: u32| rank.iter().position(|&r| r == t).unwrap_or(0);
            hits.sort_by(|a, b| at(a.target).cmp(&at(b.target)).then(a.order.total_cmp(&b.order)));
        };
        match self.sort {
            SortOrder::Any | SortOrder::All => group(&mut hits, false),
            SortOrder::Closest | SortOrder::AllSorted => group(&mut hits, true),
        }
        if matches!(self.sort, SortOrder::Any | SortOrder::Closest)
            && let Some(t) = hits.first().map(|h| h.target)
        {
            hits.retain(|h| h.target == t);
        }
        hits
    }

    /// This cascade's events: (field, value or list), given the draws as they are now.
    pub(crate) fn sense(&mut self, draws: &[Draw], world: Mat4) -> Vec<(&'static str, Picked)> {
        let mut out = Vec::new();
        // Disabled: not evaluated, and reported inactive (38.2.2). The picked fields are not sent and
        // keep what they last said, so re-enabled with nothing picked they are cleared then.
        if !self.enabled {
            if std::mem::take(&mut self.active) {
                out.push(("isActive", Picked::Bool(false)));
            }
            return out;
        }
        let hits = self.hits(draws, world);
        let active = !hits.is_empty();
        if active != self.active {
            self.active = active;
            out.push(("isActive", Picked::Bool(active)));
        }
        if !active {
            // Nothing picked: the picked fields hold no values (38.4.1, 38.4.3), sent when they had some.
            if !self.picked.is_empty() {
                out.push(("pickedPoint", Picked::Points(Vec::new())));
                if matches!(self.shape, PickShape::Segments(_)) {
                    out.push(("pickedNormal", Picked::Points(Vec::new())));
                    out.push(("pickedTextureCoordinate", Picked::Points(Vec::new())));
                }
            }
            self.picked.clear();
            self.normals.clear();
            return out;
        }
        if matches!(self.shape, PickShape::Segments(_) | PickShape::Points(_)) {
            let inv = world.inverse();
            let points: Vec<Vec3> = hits.iter().map(|h| inv.transform_point3(h.point)).collect();
            if points.len() != self.picked.len()
                || points.iter().zip(&self.picked).any(|(a, b)| a.distance_squared(*b) > 1e-12)
            {
                self.picked.clone_from(&points);
                out.push(("pickedPoint", Picked::Points(points)));
                if matches!(self.shape, PickShape::Segments(_)) {
                    // Normals go back by the inverse transpose of the inverse: the transpose.
                    let nm = world.transpose();
                    self.normals = hits.iter().map(|h| nm.transform_vector3(h.normal).normalize_or_zero()).collect();
                    out.push(("pickedNormal", Picked::Points(self.normals.clone())));
                    out.push(("pickedTextureCoordinate", Picked::Points(hits.iter().map(|h| h.texcoord).collect())));
                }
            }
        }
        out
    }
}

/// A pick sensor's output before it is put in the event pool.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Picked {
    Bool(bool),
    Points(Vec<Vec3>),
}
