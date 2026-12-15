//! The NURBS component through whole scenes: geometry tessellated at load, and the NURBS interpolators.

use glam::{Vec2, Vec3};
use x3d_scene::runtime::Value;
use x3d_scene::{Scene, Topology, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

const CIRCLE_KNOT: &str = "0 0 0 1 1 2 2 3 3 4 4 4";
const CIRCLE_WEIGHT: &str = "1 0.70710678 1 0.70710678 1 0.70710678 1 0.70710678 1";
// Homogeneous control points (27.2.3, NRB-4): each corner (±1, ±1) times its weight √½.
const CIRCLE: &str = "1 0 0, 0.70710678 0.70710678 0, 0 1 0, -0.70710678 0.70710678 0, -1 0 0, \
                      -0.70710678 -0.70710678 0, 0 -1 0, 0.70710678 -0.70710678 0, 1 0 0";
const CIRCLE_2D: &str = "1 0, 0.70710678 0.70710678, 0 1, -0.70710678 0.70710678, -1 0, \
                         -0.70710678 -0.70710678, 0 -1, 0.70710678 -0.70710678, 1 0";

#[test]
fn a_rational_nurbs_curve_is_an_exact_circle() {
    let s = scene(&format!(
        "<Shape><NurbsCurve order='3' knot='{CIRCLE_KNOT}' weight='{CIRCLE_WEIGHT}' tessellation='64'>\
         <Coordinate containerField='controlPoint' point='{CIRCLE}'/></NurbsCurve></Shape>"
    ));
    assert!(s.report.is_lossless(), "{}", s.report);
    let m = &s.draws[0].mesh;
    assert_eq!(m.topology, Topology::Lines);
    assert_eq!(m.primitive_count(), 64);
    for v in &m.vertices {
        assert!((Vec3::from(v.position).length() - 1.0).abs() < 1e-4, "{:?}", v.position);
    }
}

#[test]
fn a_patch_surface_honours_its_tessellation_and_faces_its_normals() {
    // A flat bilinear 2 × 2 patch in the XY plane, 4 × 3 segments.
    let s = scene(
        "<Shape><NurbsPatchSurface uDimension='2' vDimension='2' uOrder='2' vOrder='2' uTessellation='4' vTessellation='3'>\
         <Coordinate containerField='controlPoint' point='0 0 0, 2 0 0, 0 1 0, 2 1 0'/></NurbsPatchSurface></Shape>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    let m = &s.draws[0].mesh;
    assert!(m.solid, "NURBS surfaces are solid by default");
    assert_eq!(m.primitive_count(), 4 * 3 * 2);
    assert_eq!(m.vertices.len(), 5 * 4);
    // u × v = +Z: the front faces +Z, wound counter-clockwise seen from there.
    assert!(m.vertices.iter().all(|v| Vec3::from(v.normal).abs_diff_eq(Vec3::Z, 1e-4)));
    for t in m.indices.chunks_exact(3) {
        let p = [t[0], t[1], t[2]].map(|k| Vec3::from(m.vertices[k as usize].position));
        assert!((p[1] - p[0]).cross(p[2] - p[0]).z > 0.0);
    }
    // Default texture coordinates run 0..1 over the parameter domain.
    let corner = m.vertices.iter().find(|v| v.position == [2.0, 1.0, 0.0]).unwrap();
    assert_eq!(corner.texcoord, [1.0, 1.0, 0.0]);
}

#[test]
fn mismatched_dimensions_warn_and_draw_nothing() {
    let s = scene(
        "<Shape><NurbsPatchSurface uDimension='3' vDimension='3'>\
         <Coordinate point='0 0 0, 1 0 0, 0 1 0, 1 1 0'/></NurbsPatchSurface></Shape>",
    );
    assert!(s.draws.is_empty());
    assert!(s.report.warnings.iter().any(|w| w.contains("NurbsPatchSurface")), "{:?}", s.report.warnings);
}

#[test]
fn a_trimming_circle_cuts_a_hole() {
    // A circle of radius ¼ about (½, ½), its corners times their weight √½ (homogeneous, NRB-4).
    let hole = "0.75 0.5, 0.53033 0.176777, 0.5 0.25, 0.176777 0.176777, 0.25 0.5, 0.176777 0.53033, 0.5 0.75, 0.53033 0.53033, 0.75 0.5";
    let s = scene(&format!(
        "<Shape><NurbsTrimmedSurface uDimension='2' vDimension='2' uOrder='2' vOrder='2' uTessellation='20' vTessellation='20'>\
         <Coordinate containerField='controlPoint' point='0 0 0, 1 0 0, 0 1 0, 1 1 0'/>\
         <Contour2D containerField='trimmingContour'><NurbsCurve2D order='3' tessellation='64' knot='{CIRCLE_KNOT}' \
         weight='{CIRCLE_WEIGHT}' controlPoint='{hole}'/></Contour2D></NurbsTrimmedSurface></Shape>"
    ));
    assert!(s.report.is_lossless(), "{}", s.report);
    let m = &s.draws[0].mesh;
    let mut area = 0.0;
    for t in m.indices.chunks_exact(3) {
        let p = [t[0], t[1], t[2]].map(|k| Vec3::from(m.vertices[k as usize].position));
        let centroid = (p[0] + p[1] + p[2]) / 3.0;
        assert!(centroid.truncate().distance(Vec2::splat(0.5)) > 0.24, "a triangle inside the hole at {centroid}");
        area += (p[1] - p[0]).cross(p[2] - p[0]).z * 0.5;
    }
    let expected = 1.0 - std::f32::consts::PI * 0.25 * 0.25;
    assert!((area - expected).abs() < 2e-3, "area {area}, expected {expected}");
}

#[test]
fn a_swung_surface_is_a_surface_of_revolution() {
    let s = scene(&format!(
        "<Shape><NurbsSwungSurface>\
         <ContourPolyline2D containerField='profileCurve' controlPoint='1 0 1 2'/>\
         <NurbsCurve2D containerField='trajectoryCurve' order='3' tessellation='32' knot='{CIRCLE_KNOT}' \
         weight='{CIRCLE_WEIGHT}' controlPoint='{CIRCLE_2D}'/></NurbsSwungSurface></Shape>"
    ));
    assert!(s.report.is_lossless(), "{}", s.report);
    let m = &s.draws[0].mesh;
    // A cylinder of radius 1 from y = 0 to 2, normals pointing away from the axis.
    for v in &m.vertices {
        let p = Vec3::from(v.position);
        assert!((Vec2::new(p.x, p.z).length() - 1.0).abs() < 1e-4 && (-1e-5..=2.0001).contains(&p.y), "{p}");
        let n = Vec3::from(v.normal);
        assert!(n.y.abs() < 1e-3 && n.dot(Vec3::new(p.x, 0.0, p.z)) > 0.9, "normal {n} at {p}");
    }
}

#[test]
fn a_swept_surface_follows_its_trajectory() {
    let s = scene(&format!(
        "<Shape><NurbsSweptSurface>\
         <NurbsCurve2D containerField='crossSectionCurve' order='3' tessellation='16' knot='{CIRCLE_KNOT}' \
         weight='{CIRCLE_WEIGHT}' controlPoint='{CIRCLE_2D}'/>\
         <NurbsCurve containerField='trajectoryCurve' order='2' tessellation='4'><Coordinate point='0 0 0, 0 3 0'/></NurbsCurve>\
         </NurbsSweptSurface></Shape>"
    ));
    assert!(s.report.is_lossless(), "{}", s.report);
    let b = s.draws[0].mesh.bounds;
    assert!(
        b.min.abs_diff_eq(Vec3::new(-1.0, 0.0, -1.0), 1e-4) && b.max.abs_diff_eq(Vec3::new(1.0, 3.0, 1.0), 1e-4),
        "{b:?}"
    );
}

#[test]
fn nurbs_interpolators_send_points_on_their_curves() {
    let mut s = scene(&format!(
        "<NurbsPositionInterpolator DEF='P' order='3' knot='{CIRCLE_KNOT}' weight='{CIRCLE_WEIGHT}'>\
           <Coordinate containerField='controlPoint' point='{CIRCLE}'/></NurbsPositionInterpolator>\
         <NurbsOrientationInterpolator DEF='O' order='3' knot='{CIRCLE_KNOT}' weight='{CIRCLE_WEIGHT}'>\
           <Coordinate containerField='controlPoint' point='{CIRCLE}'/></NurbsOrientationInterpolator>\
         <NurbsSurfaceInterpolator DEF='S' uDimension='2' vDimension='2' uOrder='2' vOrder='2'>\
           <Coordinate containerField='controlPoint' point='0 0 0, 2 0 0, 0 2 0, 2 2 0'/></NurbsSurfaceInterpolator>\
         <Transform DEF='T'><Shape><Box/></Shape></Transform>\
         <ROUTE fromNode='P' fromField='value_changed' toNode='T' toField='set_translation'/>\
         <ROUTE fromNode='O' fromField='value_changed' toNode='T' toField='set_rotation'/>\
         <ROUTE fromNode='S' fromField='position_changed' toNode='T' toField='set_scale'/>"
    ));
    assert!(s.report.is_lossless(), "{}", s.report);
    // Knot 1 of 0..4 is a quarter of the way round: (0, 1, 0), heading −X.
    let out = s.inject("P", "set_fraction", Value::Float(1.0), 0.0);
    let p = out.iter().find_map(|(d, f, v)| (d == "P" && f == "value").then_some(*v));
    let Some(Value::Vec3(p)) = p else { panic!("{out:?}") };
    assert!(p.abs_diff_eq(Vec3::Y, 1e-3), "{p}");
    let out = s.inject("O", "set_fraction", Value::Float(1.0), 0.0);
    let Some(Value::Rotation(q)) = out.iter().find_map(|(d, _, v)| (d == "O").then_some(*v)) else { panic!("{out:?}") };
    assert!((q * Vec3::Z).abs_diff_eq(Vec3::NEG_X, 1e-2), "{}", q * Vec3::Z);
    let out = s.inject("S", "set_fraction", Value::Vec2(Vec2::new(0.25, 0.5)), 0.0);
    let Some(Value::Vec3(p)) = out.iter().find_map(|(d, f, v)| (d == "S" && f == "position").then_some(*v)) else {
        panic!("{out:?}")
    };
    // The domain of a 2-point, order-2 direction is 0..1.
    assert!(p.abs_diff_eq(Vec3::new(0.5, 1.0, 0.0), 1e-4), "{p}");
}

#[test]
fn the_sample_scene_loads_without_loss() {
    let s = x3d_scene::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes/30_nurbs.x3d")).unwrap();
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.draws.len(), 5);
}
