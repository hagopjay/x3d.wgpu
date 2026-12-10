//! The Geometry2D component: flat shapes in the local XY plane (z = 0), facing +Z.
//!
//! 🎨 Arcs and circles are polylines; Disk2D, ArcClose2D, Rectangle2D and TriangleSet2D are filled and two-sided
//! (`solid` defaults to FALSE for them). Filled shapes get texture coordinates from their bounding square, so an
//! image covers a Disk2D the way it covers a Rectangle2D of the same size. Angles run counter-clockwise from +X.

use std::f32::consts::TAU;

use glam::{Vec2, Vec3, Vec4};

use crate::geometry::{Binding, point_set, polylines};
use crate::scene::{Mesh, Topology, Vertex};

/// The arc from `start` to `end` (radians): X3D draws a full circle when they are equal, and goes the positive way
/// round (an `end` below `start` wraps).
fn sweep(start: f32, end: f32) -> (f32, f32) {
    let mut span = end - start;
    if span.abs() < 1e-6 || span.abs() >= TAU - 1e-6 {
        span = TAU;
    } else if span < 0.0 {
        span = span.rem_euclid(TAU);
    }
    (start, span)
}

/// Points along an arc of `radius`, `segments` per full turn (at least 4 per arc).
fn arc_points(radius: f32, start: f32, span: f32, segments: u32) -> Vec<Vec2> {
    let n = ((segments as f32 * span / TAU).ceil() as u32).max(4);
    (0..=n).map(|k| Vec2::from_angle(start + span * k as f32 / n as f32) * radius).collect()
}

fn line_strip(points: &[Vec2]) -> Mesh {
    let p: Vec<Vec3> = points.iter().map(|v| v.extend(0.0)).collect();
    polylines(&p, &[(0..p.len() as u32).collect()], &Binding::None)
}

/// Flat triangles facing +Z, texture coordinates from the square `lo`..`hi`.
pub(crate) fn flat(points: &[Vec2], triangles: &[[u32; 3]], lo: Vec2, hi: Vec2) -> Mesh {
    let size = (hi - lo).max(Vec2::splat(1e-12));
    let vertices = points
        .iter()
        .map(|&p| Vertex {
            position: p.extend(0.0).into(),
            normal: [0.0, 0.0, 1.0],
            color: [1.0; 4],
            texcoord: ((p - lo) / size).extend(0.0).into(),
        })
        .collect();
    // Counter-clockwise seen from +Z.
    let indices = triangles
        .iter()
        .flat_map(|&[a, b, c]| {
            let (pa, pb, pc) = (points[a as usize], points[b as usize], points[c as usize]);
            if (pb - pa).perp_dot(pc - pa) >= 0.0 { [a, b, c] } else { [a, c, b] }
        })
        .collect();
    let mut mesh = Mesh::new(Topology::Triangles, vertices, indices);
    mesh.solid = false;
    mesh
}

/// `Arc2D`: an open arc.
pub fn arc(radius: f32, start: f32, end: f32, segments: u32) -> Mesh {
    let (start, span) = sweep(start, end);
    line_strip(&arc_points(radius, start, span, segments))
}

/// `Circle2D`.
pub fn circle(radius: f32, segments: u32) -> Mesh {
    line_strip(&arc_points(radius, 0.0, TAU, segments))
}

/// `ArcClose2D`: the arc closed through the centre (`PIE`) or by a straight line (`CHORD`).
pub fn arc_close(radius: f32, start: f32, end: f32, pie: bool, segments: u32) -> Mesh {
    let (start, span) = sweep(start, end);
    let mut points = arc_points(radius, start, span, segments);
    let n = points.len() as u32;
    let triangles: Vec<[u32; 3]> = if pie {
        points.push(Vec2::ZERO);
        (0..n - 1).map(|k| [n, k, k + 1]).collect()
    } else {
        (1..n - 1).map(|k| [0, k, k + 1]).collect()
    };
    flat(&points, &triangles, Vec2::splat(-radius), Vec2::splat(radius))
}

/// `Disk2D`: a disk, a ring when `inner > 0`, and only a circle when the radii are equal.
pub fn disk(inner: f32, outer: f32, segments: u32) -> Mesh {
    let (inner, outer) = (inner.min(outer).max(0.0), inner.max(outer));
    if outer - inner < 1e-6 {
        return circle(outer, segments);
    }
    let rim = arc_points(outer, 0.0, TAU, segments);
    let n = rim.len() as u32;
    let (points, triangles): (Vec<Vec2>, Vec<[u32; 3]>) = if inner <= 0.0 {
        let mut p = rim;
        p.push(Vec2::ZERO);
        (p, (0..n - 1).map(|k| [n, k, k + 1]).collect())
    } else {
        let mut p = rim;
        p.extend(arc_points(inner, 0.0, TAU, segments));
        let t = (0..n - 1).flat_map(|k| [[k, k + 1, n + k + 1], [k, n + k + 1, n + k]]).collect();
        (p, t)
    };
    flat(&points, &triangles, Vec2::splat(-outer), Vec2::splat(outer))
}

/// `Rectangle2D`, centred.
pub fn rectangle(size: Vec2) -> Mesh {
    let h = size * 0.5;
    let points = [Vec2::new(-h.x, -h.y), Vec2::new(h.x, -h.y), h, Vec2::new(-h.x, h.y)];
    flat(&points, &[[0, 1, 2], [0, 2, 3]], -h, h)
}

/// `TriangleSet2D`: every three vertices make a triangle (a remainder is ignored).
pub fn triangle_set(vertices: &[Vec2]) -> Mesh {
    let n = vertices.len() as u32 / 3;
    let triangles: Vec<[u32; 3]> = (0..n).map(|t| [3 * t, 3 * t + 1, 3 * t + 2]).collect();
    let (lo, hi) = vertices.iter().fold((Vec2::INFINITY, Vec2::NEG_INFINITY), |(lo, hi), &p| (lo.min(p), hi.max(p)));
    flat(&vertices[..3 * n as usize], &triangles, lo, hi)
}

/// `Polyline2D`.
pub fn polyline(points: &[Vec2]) -> Mesh {
    line_strip(points)
}

/// `Polypoint2D`.
pub fn polypoint(points: &[Vec2]) -> Mesh {
    let p: Vec<Vec3> = points.iter().map(|v| v.extend(0.0)).collect();
    point_set(&p, None::<&[Vec4]>)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(m: &Mesh) -> f32 {
        let p = |i: u32| Vec3::from(m.vertices[i as usize].position);
        m.indices.chunks_exact(3).map(|t| (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).z * 0.5).sum()
    }

    #[test]
    fn filled_shapes_face_plus_z_with_the_right_area() {
        use std::f32::consts::PI;
        assert!((area(&rectangle(Vec2::new(2.0, 3.0))) - 6.0).abs() < 1e-5);
        assert!((area(&disk(0.0, 1.0, 128)) - PI).abs() < 0.01);
        assert!((area(&disk(0.5, 1.0, 128)) - 0.75 * PI).abs() < 0.01, "a ring");
        assert!((area(&arc_close(1.0, 0.0, PI / 2.0, true, 128)) - PI / 4.0).abs() < 0.01, "a quarter pie");
        assert!((area(&arc_close(1.0, 0.0, PI / 2.0, false, 128)) - (PI / 4.0 - 0.5)).abs() < 0.01, "its chord cap");
        let t = triangle_set(&[Vec2::ZERO, Vec2::new(0.0, 1.0), Vec2::X, Vec2::ZERO]);
        assert!((area(&t) - 0.5).abs() < 1e-6, "clockwise input is turned to face +Z; the spare vertex is dropped");
    }

    #[test]
    fn arcs_and_circles_are_lines() {
        use std::f32::consts::PI;
        let a = arc(2.0, 0.0, PI / 2.0, 64);
        assert_eq!(a.topology, Topology::Lines);
        let last = Vec3::from(a.vertices.last().unwrap().position);
        assert!((last - Vec3::new(0.0, 2.0, 0.0)).length() < 1e-5, "{last}");
        // Equal angles: a full circle. An end below the start wraps the positive way.
        let full = arc(1.0, 1.0, 1.0, 64);
        let (f, l) = (Vec3::from(full.vertices[0].position), Vec3::from(full.vertices.last().unwrap().position));
        assert!((f - l).length() < 1e-5);
        assert!((sweep(PI, 0.0).1 - PI).abs() < 1e-6);
        assert_eq!(disk(1.0, 1.0, 32).topology, Topology::Lines, "equal radii: a circle");
        assert_eq!(polypoint(&[Vec2::ZERO, Vec2::ONE]).topology, Topology::Points);
    }

    #[test]
    fn disk_texture_covers_its_bounding_square() {
        let d = disk(0.0, 2.0, 32);
        let centre = d.vertices.last().unwrap().texcoord;
        assert_eq!(centre, [0.5, 0.5, 0.0]);
    }
}
