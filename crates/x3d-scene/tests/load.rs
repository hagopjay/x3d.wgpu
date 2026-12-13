//! Integration tests: they use the crate exactly as a user would
//! (only the public API), from the outside.

use glam::{Mat4, Vec3};
use proptest::prelude::*;
use x3d_scene::{LightKind, Topology, parse_str};

/// Wrap scene content in the X3D boilerplate.
fn x3d(body: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE X3D PUBLIC "ISO//Web3D//DTD X3D 4.0//EN" "https://www.web3d.org/specifications/x3d-4.0.dtd">
<X3D profile='Interchange' version='4.0'><head><meta name='title' content='test'/></head>
<Scene>{body}</Scene></X3D>"#
    )
}

#[test]
fn def_use_builds_geometry_once() {
    let s = parse_str(&x3d("<Shape><Sphere DEF='Ball' radius='0.5'/></Shape>
         <Transform translation='2 0 0'><Shape><Sphere USE='Ball'/></Shape></Transform>"))
    .unwrap();
    assert_eq!(s.draws.len(), 2);
    assert_eq!(s.report.stats.unique_meshes, 1, "USE should share the mesh");
    assert!(std::sync::Arc::ptr_eq(&s.draws[0].mesh, &s.draws[1].mesh));
    assert_eq!(s.draws[1].transform, Mat4::from_translation(Vec3::X * 2.0));
}

#[test]
fn use_of_a_whole_transform() {
    let s = parse_str(&x3d("<Transform DEF='T' translation='0 1 0'><Shape><Box/></Shape></Transform>
         <Transform translation='5 0 0'><Transform USE='T'/></Transform>"))
    .unwrap();
    let positions: Vec<Vec3> = s.draws.iter().map(|d| d.transform.w_axis.truncate()).collect();
    assert_eq!(positions, [Vec3::Y, Vec3::new(5.0, 1.0, 0.0)]);
}

#[test]
fn switch_draws_only_its_choice() {
    let s = parse_str(&x3d(
        "<Switch whichChoice='1'><Shape><Box/></Shape><Shape><Sphere/></Shape><Shape><Cone/></Shape></Switch>
         <Switch><Shape><Box/></Shape></Switch>",
    ))
    .unwrap();
    assert_eq!(s.draws.len(), 1);
    assert!(s.draws[0].mesh.label.starts_with("Sphere"));
}

#[test]
fn nested_transforms_compose_parent_first() {
    let s = parse_str(&x3d("<Transform translation='1 0 0'><Transform scale='2 2 2'><Transform translation='1 0 0'>
           <Shape><Box/></Shape></Transform></Transform></Transform>"))
    .unwrap();
    // 1 + 2·1 = 3 along x.
    let origin = s.draws[0].transform.transform_point3(Vec3::ZERO);
    assert!((origin - Vec3::new(3.0, 0.0, 0.0)).length() < 1e-6);
}

#[test]
fn indexed_face_set_with_per_face_colours() {
    let s = parse_str(&x3d("<Shape><Appearance><Material/></Appearance>
           <IndexedFaceSet coordIndex='0 1 2 3 -1 0 3 4' colorPerVertex='false'>
             <Coordinate point='0 0 0 1 0 0 1 1 0 0 1 0 -1 0.5 0'/>
             <Color color='1 0 0 0 0 1'/>
           </IndexedFaceSet></Shape>"))
    .unwrap();
    let m = &s.draws[0].mesh;
    assert!(m.has_colors);
    assert_eq!(m.primitive_count(), 3); // quad (2) + triangle (1)
    let colours: std::collections::HashSet<[u32; 4]> = m.vertices.iter().map(|v| v.color.map(f32::to_bits)).collect();
    assert_eq!(colours.len(), 2);
}

#[test]
fn lines_and_points_are_unlit() {
    let s = parse_str(&x3d("<Shape><Appearance><Material emissiveColor='1 0 0'/></Appearance>
           <IndexedLineSet coordIndex='0 1 2 -1'><Coordinate point='0 0 0 1 0 0 1 1 0'/></IndexedLineSet></Shape>
         <Shape><PointSet><Coordinate point='0 0 0 1 1 1'/></PointSet></Shape>"))
    .unwrap();
    assert_eq!(s.draws[0].mesh.topology, Topology::Lines);
    assert_eq!(s.draws[0].mesh.primitive_count(), 2);
    assert!(s.draws[0].material.unlit);
    assert_eq!(s.draws[1].mesh.topology, Topology::Points);
    assert_eq!(s.report.stats.points, 2);
}

#[test]
fn lights_are_in_world_space() {
    let s = parse_str(&x3d("<Transform rotation='0 1 0 1.5707963'><DirectionalLight direction='0 0 -1'/></Transform>
         <Transform translation='0 3 0'><PointLight location='1 0 0'/></Transform>
         <PointLight on='false'/>"))
    .unwrap();
    assert_eq!(s.lights.len(), 3, "lights that are off are kept (an event may turn them on)");
    assert!(s.lights[0].on && s.lights[1].on && !s.lights[2].on);
    let LightKind::Directional { direction } = s.lights[0].kind else { panic!("not directional") };
    assert!((direction - Vec3::NEG_X).length() < 1e-5, "{direction}");
    let LightKind::Point { location, .. } = s.lights[1].kind else { panic!("not a point light") };
    assert_eq!(location, Vec3::new(1.0, 3.0, 0.0));
}

#[test]
fn navigation_info_and_viewpoint() {
    let s = parse_str(&x3d("<NavigationInfo headlight='false'/>
         <Viewpoint description='Front' position='0 1 5' fieldOfView='0.5'/>"))
    .unwrap();
    assert!(!s.headlight);
    assert_eq!(s.viewpoints[0].description, "Front");
    assert_eq!(s.viewpoints[0].position, Vec3::new(0.0, 1.0, 5.0));
}

#[test]
fn unsupported_nodes_are_reported_not_dropped_silently() {
    let s = parse_str(&x3d("<FutureNode/>
         <TouchSensor DEF='Touch'/><TimeSensor DEF='Clock'/>
         <ROUTE fromNode='Touch' fromField='touchTime' toNode='Clock' toField='set_startTime'/>
         <Shape><Appearance><ImageTexture url='\"a.png\"'/><Material/></Appearance><Box/></Shape>"))
    .unwrap();
    assert_eq!(s.report.unsupported.get("FutureNode"), Some(&1));
    // A ROUTEd TouchSensor runs (picked by `Scene::pointer`): neither approximated nor ignored.
    assert!(!s.report.approximated.keys().any(|k| k.starts_with("TouchSensor")), "{:?}", s.report.approximated);
    assert!(!s.report.ignored.keys().any(|k| k.starts_with("TouchSensor")), "{:?}", s.report.ignored);
    assert_eq!(s.report.stats.routes, 1);
    assert!(s.report.unsupported.keys().any(|k| k.starts_with("ImageTexture")));
    assert_eq!(s.draws.len(), 1, "the box still draws, untextured");
}

#[test]
fn bad_field_values_keep_their_default_unless_strict() {
    let doc = x3d("<Shape><Box size='1 two 3'/></Shape><Shape><Sphere/></Shape>");
    let lenient = parse_str(&doc).unwrap();
    assert_eq!(lenient.draws.len(), 2, "the Box draws at its default size");
    assert_eq!(lenient.report.warnings.len(), 1);
    let w = &lenient.report.warnings[0];
    assert!(w.contains("`two` is not a number") && w.contains("keeps its default"), "{w}");
    assert_eq!(lenient.bounds().size(), glam::Vec3::splat(2.0));

    let strict = x3d_scene::parse_str_with(&doc, &x3d_scene::LoadOptions { strict: true, ..Default::default() });
    assert!(matches!(strict, Err(x3d_scene::Error::Field { line: 4, .. })), "{strict:?}");
}

#[test]
fn a_bad_value_outside_a_shape_no_longer_loses_the_file() {
    // Before, a NaN in a Transform (or Light, Viewpoint…) ended the load; NaN and infinity also
    // parsed as numbers, so `translation='0 NaN 0'` loaded and turned every bound into NaN.
    let s = parse_str(&x3d("<Transform translation='1 NaN 3'><Shape><Box/></Shape></Transform>
         <Transform translation='5 0 0' scale='1 inf 1'><Shape><Box/></Shape></Transform>
         <DirectionalLight direction='0 -1'/><Viewpoint position='0 0 1e39'/>"))
    .unwrap();
    assert_eq!(s.draws.len(), 2);
    assert_eq!(s.report.warnings.len(), 4, "{:?}", s.report.warnings);
    let b = s.bounds();
    assert!(b.min.is_finite() && b.max.is_finite(), "{b:?}");
    assert_eq!((b.min, b.max), (glam::Vec3::splat(-1.0), glam::Vec3::new(6.0, 1.0, 1.0)));
    assert_eq!(s.lights.len(), 1);
}

#[test]
fn missing_def_is_an_error_with_the_name_when_strict() {
    let strict = x3d_scene::LoadOptions { strict: true, ..Default::default() };
    let err = x3d_scene::parse_str_with(&x3d("<Transform USE='Nope'/>"), &strict).unwrap_err();
    assert_eq!(err.to_string(), "USE='Nope' has no matching DEF");
    // A browser leaves the one node out and draws the rest.
    let s = parse_str(&x3d("<Transform USE='Nope'/><Shape><Appearance USE='Gone'/><Box/></Shape>")).unwrap();
    assert_eq!(s.draws.len(), 1, "a missing Appearance draws the default look");
    assert_eq!(s.report.warnings.len(), 2, "{:?}", s.report.warnings);
    assert!(s.report.warnings.iter().all(|w| w.contains("has no matching DEF")), "{:?}", s.report.warnings);
}

#[test]
fn classic_encoding_gets_a_helpful_message() {
    let err = parse_str("#X3D V3.3 utf8\nShape { geometry Box {} }").unwrap_err();
    assert!(err.to_string().contains("ClassicVRML"));
}

#[test]
fn elevation_grid_faces_up() {
    let s = parse_str(&x3d(
        "<Shape><ElevationGrid xDimension='3' zDimension='3' height='0 0 0 0 1 0 0 0 0' creaseAngle='3'/></Shape>",
    ))
    .unwrap();
    let m = &s.draws[0].mesh;
    assert_eq!(m.primitive_count(), 8);
    assert!(m.vertices.iter().all(|v| v.normal[1] > 0.0), "normals point up");
}

#[test]
fn strips_and_fans() {
    let s = parse_str(&x3d(
        "<Shape><TriangleStripSet stripCount='5'><Coordinate point='0 0 0 0 1 0 1 0 0 1 1 0 2 0 0'/></TriangleStripSet></Shape>
         <Shape><IndexedTriangleFanSet index='0 1 2 3 -1'><Coordinate point='0 0 0 1 0 0 1 1 0 0 1 0'/></IndexedTriangleFanSet></Shape>",
    ))
    .unwrap();
    assert_eq!(s.draws[0].mesh.primitive_count(), 3);
    assert_eq!(s.draws[1].mesh.primitive_count(), 2);
    // Strips alternate winding; after the fix-up every triangle faces +Z.
    for d in &s.draws {
        assert!(d.mesh.vertices.iter().all(|v| v.normal[2].abs() > 0.99));
        let n: Vec<f32> = d.mesh.vertices.iter().map(|v| v.normal[2]).collect();
        assert!(n.windows(2).all(|w| w[0] == w[1]), "consistent facing: {n:?}");
    }
}

#[cfg(feature = "gzip")]
#[test]
fn gzipped_files_load() {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!("x3d-scene-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("box.x3dz");
    let mut gz = flate2_writer(std::fs::File::create(&path).unwrap());
    gz.write_all(x3d("<Shape><Box/></Shape>").as_bytes()).unwrap();
    drop(gz);
    assert_eq!(x3d_scene::load(&path).unwrap().draws.len(), 1);
    std::fs::remove_dir_all(dir).ok();
}

#[cfg(feature = "gzip")]
fn flate2_writer(f: std::fs::File) -> impl std::io::Write {
    // The test borrows flate2 through x3d-scene's own dependency list.
    flate2::write::GzEncoder::new(f, flate2::Compression::fast())
}

// ---------------------------------------------------------------------------
// Property tests: proptest generates hundreds of random inputs and, when
// one fails, *shrinks* it to the smallest failing case.
// ---------------------------------------------------------------------------

proptest! {
    /// Any coordIndex, valid or not, must load without panicking; every
    /// index in the result must point at a real vertex.
    #[test]
    fn indexed_face_sets_never_panic(index in prop::collection::vec(-1i32..12, 0..60)) {
        let coord_index: Vec<String> = index.iter().map(i32::to_string).collect();
        let doc = x3d(&format!(
            "<Shape><IndexedFaceSet coordIndex='{}' creaseAngle='1'>
               <Coordinate point='0 0 0 1 0 0 1 1 0 0 1 0 0 0 1 1 0 1 1 1 1 0 1 1'/>
             </IndexedFaceSet></Shape>",
            coord_index.join(" ")
        ));
        let scene = parse_str(&doc).unwrap(); // lenient: bad indices skip the shape
        for d in &scene.draws {
            let n = d.mesh.vertices.len() as u32;
            prop_assert!(d.mesh.indices.iter().all(|&i| i < n));
            prop_assert_eq!(d.mesh.indices.len() % 3, 0);
        }
    }

    /// Field parsing is total: it returns Ok or Err, never panics.
    #[test]
    fn field_parsing_never_panics(s in ".{0,40}") {
        let _ = x3d_scene::fields::grouped::<3>(&s);
        let _ = x3d_scene::fields::ints(&s);
    }

    /// Fan triangulation: an n-gon gives n − 2 triangles.
    #[test]
    fn ngon_triangle_count(n in 3usize..40) {
        let pts: Vec<String> = (0..n)
            .map(|i| { let a = i as f32 / n as f32 * std::f32::consts::TAU; format!("{} {} 0", a.cos(), a.sin()) })
            .collect();
        let idx: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let doc = x3d(&format!(
            "<Shape><IndexedFaceSet coordIndex='{}'><Coordinate point='{}'/></IndexedFaceSet></Shape>",
            idx.join(" "), pts.join(", ")
        ));
        prop_assert_eq!(parse_str(&doc).unwrap().report.stats.triangles, n - 2);
    }
}

#[test]
fn extrusion_sweeps_its_cross_section() {
    let s = x3d_scene::parse_str(
        "<X3D version='4.0'><Scene><Shape><Extrusion spine='0 0 0, 0 2 0, 0 4 0'/></Shape></Scene></X3D>",
    )
    .unwrap();
    let b = s.bounds();
    assert!((b.size() - glam::Vec3::new(2.0, 4.0, 2.0)).length() < 1e-4, "{b:?}");
    // 2 spine segments x 4 sides, and 2 caps, as triangles
    assert_eq!(s.report.stats.triangles, (2 * 4 + 2) * 2);
}

#[test]
fn instanced_shapes_place_colour_and_hang_from_their_parent() {
    let s = x3d_scene::parse_str(
        "<X3D version='4.0'><Scene><Transform translation='0 5 0'><InstancedShapes translation='1 0 0, 2 0 0' color='1 0 0, 0 1 0'>\
         <Shape><Appearance><Material/></Appearance><Box/></Shape></InstancedShapes></Transform></Scene></X3D>",
    )
    .unwrap();
    assert_eq!(s.draws.len(), 2);
    assert_eq!(s.draws[1].transform.w_axis.truncate(), glam::Vec3::new(2.0, 5.0, 0.0));
    assert_eq!(s.draws[0].material.diffuse, glam::Vec3::X);
    assert_eq!(s.materials[s.draws[1].material_id as usize].diffuse, glam::Vec3::Y);
    assert!(s.report.unsupported.is_empty(), "{:?}", s.report.unsupported);
}

#[test]
fn particle_system_is_a_shape_node() {
    let emitter = "<ConeEmitter direction='0 2 0' angle='0.5' speed='3' mass='2'/><ForcePhysicsModel force='0 -8 0'/>";
    let s = x3d_scene::parse_str(&format!(
        "<X3D version='4.0'><Scene><ParticleSystem maxParticles='10'>{emitter}</ParticleSystem></Scene></X3D>"
    ))
    .unwrap();
    let p = &s.particles[0];
    assert_eq!((p.count, p.direction, p.acceleration), (10, glam::Vec3::Y, glam::Vec3::new(0.0, -4.0, 0.0)));
    // Inside a Shape it is not valid X3D (19775-1: ParticleSystem is an X3DShapeNode), and is not drawn.
    let s = x3d_scene::parse_str(&format!(
        "<X3D version='4.0'><Scene><Shape><ParticleSystem>{emitter}</ParticleSystem></Shape></Scene></X3D>"
    ))
    .unwrap();
    assert!(s.particles.is_empty());
}
