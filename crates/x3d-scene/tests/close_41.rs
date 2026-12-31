//! Closing X3D 4.1 coverage: nodes the support table used to call skipped, and the 4.1 additions.

use x3d_scene::parse_str;

fn scene(body: &str) -> x3d_scene::Scene {
    x3d_scene::parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

#[test]
fn texture_properties_set_boundary_modes_and_filter() {
    let s = scene(
        "<Shape><Appearance><PixelTexture image='2 1 3 0xff0000 0x0000ff'>
           <TextureProperties boundaryModeS='CLAMP_TO_EDGE' boundaryModeT='REPEAT' magnificationFilter='AVG_PIXEL'/>
         </PixelTexture></Appearance><Box/></Shape>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    let t = s.draws[0].material.textures.base.as_ref().unwrap();
    assert!(!t.repeat_s && t.repeat_t && !t.nearest, "{t:?}");

    let s = scene(
        "<Shape><Appearance><PixelTexture image='1 1 1 0xff' repeatS='false'>
           <TextureProperties boundaryModeS='MIRRORED_REPEAT' borderWidth='1'/></PixelTexture></Appearance><Box/></Shape>",
    );
    let t = s.draws[0].material.textures.base.as_ref().unwrap();
    assert!(t.repeat_s && t.mirror == [true, false], "{t:?}");
    assert_eq!(s.report.approximated.len(), 1, "{}", s.report);
}

#[test]
fn handled_nodes_are_not_counted_as_skipped() {
    let s = scene(
        "<ProtoDeclare name='P'><ProtoBody><Shape><Box/></Shape></ProtoBody></ProtoDeclare>
         <ProtoInstance name='P'/>
         <Shape><IndexedFaceSet coordIndex='0 1 2'><CoordinateDouble point='0 0 0 1 0 0 0 1 0'/></IndexedFaceSet></Shape>
         <Shape><Appearance><PixelTexture image='1 1 1 0xff'/>
           <MultiTextureTransform><TextureTransform scale='2 2'/></MultiTextureTransform></Appearance><Box/></Shape>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.draws.len(), 3);
    assert_eq!(s.draws[2].material.texture_matrix, glam::Mat4::from_scale(glam::Vec3::new(2.0, 2.0, 1.0)));
}

fn scene_dir(files: &[(&str, &[u8])], x3d: &str) -> x3d_scene::Scene {
    let dir =
        std::env::temp_dir().join(format!("x3d-close41-{}-{}", std::process::id(), files.first().map_or("", |f| f.0)));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, bytes) in files {
        std::fs::write(dir.join(name), bytes).unwrap();
    }
    std::fs::write(dir.join("s.x3d"), format!("<X3D><Scene>{x3d}</Scene></X3D>")).unwrap();
    let s = x3d_scene::load(dir.join("s.x3d")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    s
}

const OBJ: &[u8] = b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n";

#[test]
fn inline_geometry_reads_mesh_files() {
    let ply = b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
                property uchar red\nproperty uchar green\nproperty uchar blue\nelement face 1\n\
                property list uchar int vertex_indices\nend_header\n0 0 0 255 0 0\n1 0 0 255 0 0\n0 1 0 255 0 0\n3 0 1 2\n";
    let stl = b"solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 2 0 0\nvertex 0 2 0\nendloop\nendfacet\nendsolid t\n";
    let s = scene_dir(
        &[("q.obj", OBJ), ("c.ply", ply), ("t.stl", stl)],
        "<Shape><InlineGeometry url='\"q.obj\"'/></Shape>
         <Shape><InlineGeometry url='\"missing.obj\" \"c.ply\"' solid='true'/></Shape>
         <Shape><InlineGeometry url='\"t.stl\"' smooth='false'/></Shape>
         <Shape><InlineGeometry url='\"q.obj\"' load='false'/></Shape>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.draws.len(), 3, "load='false' draws nothing");
    let tris = |d: usize| s.draws[d].mesh.indices.len() / 3;
    assert_eq!((tris(0), tris(1), tris(2)), (2, 1, 1));
    // InlineGeometry is two-sided unless it says otherwise; vertex colours come through.
    assert!(!s.draws[0].mesh.solid && s.draws[1].mesh.solid);
    assert!(s.draws[1].mesh.has_colors);
    assert_eq!(s.draws[1].mesh.vertices[0].color, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(s.draws[2].mesh.bounds.max, glam::Vec3::new(2.0, 2.0, 0.0));
}

#[test]
fn inline_geometry_that_reads_nothing_warns() {
    let s =
        scene_dir(&[("x.obj", b"v 0 0 0\nf 1 2 3\n")], "<Shape><InlineGeometry url='\"x.obj\" \"y.gltf\"'/></Shape>");
    assert!(s.draws.is_empty());
    assert_eq!(s.report.warnings.len(), 1, "{}", s.report);
    assert!(s.report.warnings[0].contains("out of range"), "{}", s.report);
}

#[test]
fn font_library_fonts_are_named_by_family() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes/50_inline_geometry_fonts.x3d");
    let s = x3d_scene::load(&path).unwrap();
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.draws.len(), 7);
    // The library names its font by the file's own family when `family` is empty.
    let lib = x3d_scene::text::LoadedFont::new(
        std::fs::read(path.parent().unwrap().join("fonts/Caladea-Italic-ascii.ttf")).unwrap(),
        "",
    )
    .unwrap();
    assert_eq!(lib.family, "Caladea");
}

#[test]
fn a_font_style_prefers_the_first_family_it_names() {
    let font = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes/fonts/Caladea-Italic-ascii.ttf"),
    )
    .unwrap();
    let text =
        |family: &str| format!("<Shape><Text string='\"Wide WW\"'><FontStyle family='{family}'/></Text></Shape>");
    let width = |family: &str| {
        let s =
            scene_dir(&[("f.ttf", &font)], &format!("<FontLibrary family='Mine' url='\"f.ttf\"'/>{}", text(family)));
        assert!(s.report.is_lossless(), "{}", s.report);
        let b = s.draws[0].mesh.bounds;
        b.max.x - b.min.x
    };
    let (mine, serif, mine_after_serif) = (width("\"Mine\""), width("\"SERIF\""), width("\"SERIF\" \"Mine\""));
    assert!((mine - serif).abs() > 0.05, "the library font draws differently: {mine} vs {serif}");
    assert_eq!(serif, mine_after_serif, "a built-in family named first wins");
    // A library whose file is not a font warns once and draws the built-in one.
    let s = scene_dir(&[("g.ttf", b"not a font")], &format!("<FontLibrary url='\"g.ttf\"'/>{}", text("\"X\"")));
    assert_eq!(s.report.warnings.len(), 1, "{}", s.report);
    assert_eq!(s.draws.len(), 1);
}

const FIGURE: &str = "<HAnimHumanoid DEF='H' name='h'>
  <HAnimJoint containerField='skeleton' name='humanoid_root' center='0 1 0'>
    <HAnimJoint DEF='Arm' name='r_shoulder' center='0 1 0'>
      <HAnimSegment name='r_upperarm'><Transform translation='1 1 0'><Shape><Box size='0.1 0.1 0.1'/></Shape></Transform></HAnimSegment>
    </HAnimJoint>
  </HAnimJoint>
  <HAnimPose DEF='P' name='up' transitionDuration='2'><HAnimJoint name='r_shoulder' rotation='0 0 1 1.5707963'/></HAnimPose>
</HAnimHumanoid>";

/// Where the arm's box is now.
fn hand(s: &x3d_scene::Scene) -> glam::Vec3 {
    s.nodes[s.draws[0].node as usize].world.transform_point3(glam::Vec3::ZERO)
}

#[test]
fn hanim_pose_by_fraction_and_reset() {
    use x3d_scene::runtime::Value;
    let mut s = scene(&format!(
        "{FIGURE}<ScalarInterpolator DEF='F' key='0 1' keyValue='0 1'/>
         <ROUTE fromNode='F' fromField='value_changed' toNode='P' toField='set_fraction'/>"
    ));
    assert!(s.report.is_lossless(), "{}", s.report);
    assert!((hand(&s) - glam::Vec3::new(1.0, 1.0, 0.0)).length() < 1e-4);
    s.inject("P", "set_fraction", Value::Float(1.0), 0.1);
    // A quarter turn about the shoulder at (0, 1, 0): (1, 1) goes to (0, 2).
    assert!((hand(&s) - glam::Vec3::new(0.0, 2.0, 0.0)).length() < 1e-4, "{}", hand(&s));
    s.inject("P", "set_fraction", Value::Float(0.5), 0.2);
    let h = hand(&s);
    assert!(
        (h - glam::Vec3::new(std::f32::consts::FRAC_1_SQRT_2, 1.0 + std::f32::consts::FRAC_1_SQRT_2, 0.0)).length()
            < 1e-4,
        "{h}"
    );
    s.inject("P", "resetAllJoints", Value::Bool(true), 0.3);
    assert!((hand(&s) - glam::Vec3::new(1.0, 1.0, 0.0)).length() < 1e-4);
}

#[test]
fn hanim_pose_transition_runs_over_its_duration() {
    use x3d_scene::runtime::Value;
    let mut s = scene(&format!(
        "{FIGURE}<Switch DEF='Lamp' whichChoice='-1'><Shape><Box/></Shape></Switch>
         <BooleanFilter DEF='B'/><IntegerTrigger DEF='On' integerKey='0'/>
         <ROUTE fromNode='P' fromField='isActive' toNode='B' toField='set_boolean'/>
         <ROUTE fromNode='B' fromField='inputTrue' toNode='On' toField='set_boolean'/>
         <ROUTE fromNode='On' fromField='triggerValue' toNode='Lamp' toField='whichChoice'/>"
    ));
    assert!(s.report.is_lossless(), "{}", s.report);
    s.inject("P", "commencePose", Value::Bool(true), 1.0);
    s.advance(1.0); // the transition starts here
    assert_eq!(s.switches.iter().filter(|&&c| c == 0).count(), 1, "isActive TRUE reached the lamp");
    s.advance(2.0); // halfway
    let h = hand(&s);
    assert!(
        (h - glam::Vec3::new(std::f32::consts::FRAC_1_SQRT_2, 1.0 + std::f32::consts::FRAC_1_SQRT_2, 0.0)).length()
            < 1e-3,
        "{h}"
    );
    s.advance(4.0);
    assert!((hand(&s) - glam::Vec3::new(0.0, 2.0, 0.0)).length() < 1e-4);
    assert!(!s.poses[0].active);
}

#[test]
fn tangents_ride_with_each_vertex() {
    let s = scene(
        "<Shape><IndexedFaceSet coordIndex='0 1 2'><Coordinate point='0 0 0 1 0 0 0 1 0'/>
           <Tangent vector='1 0 0 1  0 1 0 -1  1 0 0 1'/></IndexedFaceSet></Shape>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    let m = &s.draws[0].mesh;
    assert!(m.has_tangents && m.extra.len() == m.vertices.len());
    // Each vertex takes its coordinate's tangent, w the handedness.
    let at = |p: [f32; 3]| m.extra[m.vertices.iter().position(|v| v.position == p).unwrap()].tangent;
    assert_eq!(at([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0, -1.0]);
    assert_eq!(at([0.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 1.0]);
}

#[test]
fn the_demo_scenes_load_losslessly() {
    for name in [
        "50_inline_geometry_fonts.x3d",
        "51_hanim_pose.x3d",
        "52_fill_hatching_screen_group.x3d",
        "53_vertex_attributes.x3d",
        "54_volume_pick.x3d",
    ] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes").join(name);
        let s = x3d_scene::load(&path).unwrap();
        assert!(s.report.is_lossless(), "{name}: {}", s.report);
    }
}

#[test]
fn fill_properties_reach_polygons_only() {
    let s = scene(
        "<Shape><Appearance><Material/><FillProperties filled='false' hatchStyle='6' hatchColor='1 0 0'/></Appearance>
           <Box/></Shape>
         <Shape><Appearance><Material/><FillProperties/></Appearance><Sphere/></Shape>
         <Shape><Appearance><Material/><FillProperties hatchStyle='9'/></Appearance><Box/></Shape>
         <Shape><Appearance><FillProperties/></Appearance><LineSet vertexCount='2'><Coordinate point='0 0 0 1 0 0'/></LineSet></Shape>",
    );
    let fill = |i: usize| s.draws[i].material.fill;
    let f = fill(0).unwrap();
    assert!(!f.filled && f.hatched && f.hatch_style == 6 && f.hatch_color == glam::Vec3::X, "{f:?}");
    let f = fill(1).unwrap();
    assert!(f.filled && f.hatched && f.hatch_style == 1 && f.hatch_color == glam::Vec3::ONE, "{f:?}");
    assert_eq!(fill(2).unwrap().hatch_style, 9);
    assert!(fill(3).is_none());
    // Style 9 is not one of the six: said so, once.
    assert_eq!(s.report.approximated.len(), 1, "{}", s.report);
    assert!(s.report.unsupported.is_empty(), "{}", s.report);
}

#[test]
fn screen_group_children_are_sized_in_pixels() {
    let s = scene(
        "<Transform translation='0 0 -5'><ScreenGroup><Shape><Rectangle2D size='20 10'/></Shape></ScreenGroup></Transform>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    assert!(s.nodes.iter().any(|n| matches!(n.local, x3d_scene::runtime::Local::Screen { .. })));
}

#[test]
fn vertex_attributes_follow_the_coordinates() {
    let s = scene(
        "<Shape><IndexedFaceSet coordIndex='0 1 2 -1 2 1 3'>
           <Coordinate point='0 0 0  1 0 0  0 1 0  1 1 0'/>
           <FloatVertexAttribute name='heat' numComponents='1' value='0 10 20 30'/>
           <FloatVertexAttribute name='pair' numComponents='2' value='1 2  3 4'/>
           <Matrix3VertexAttribute name='frame' value='1 0 0 0 1 0 0 0 1'/>
         </IndexedFaceSet></Shape>",
    );
    let mesh = &s.draws[0].mesh;
    assert_eq!(mesh.vertices.len(), 6, "one vertex per corner");
    let attr = |n: &str| mesh.attributes.iter().find(|a| a.name == n).unwrap();
    assert_eq!(attr("heat").values, [0.0, 10.0, 20.0, 20.0, 10.0, 30.0]);
    assert_eq!(attr("pair").components, 2);
    // Points 2 and 3 have no pair: zeros, and a warning.
    assert_eq!(attr("pair").values, [1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]);
    assert_eq!(attr("frame").components, 9);
    assert_eq!(attr("frame").values.len(), 54);
    assert_eq!(&attr("frame").values[..9], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    assert!(attr("frame").values[9..].iter().all(|&v| v == 0.0));
    assert!(s.report.unsupported.is_empty(), "{}", s.report);
    for (i, v) in mesh.vertices.iter().enumerate() {
        let expected = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]][i];
        assert_eq!([v.position[0], v.position[1]], expected);
    }
}

#[test]
fn a_mesh_without_attributes_is_still_welded() {
    let s = scene(
        "<Shape><IndexedFaceSet coordIndex='0 1 2 -1 2 1 3'><Coordinate point='0 0 0 1 0 0 0 1 0 1 1 0'/></IndexedFaceSet></Shape>",
    );
    assert_eq!(s.draws[0].mesh.vertices.len(), 4);
    assert!(s.draws[0].mesh.attributes.is_empty());
}

fn pick_sensor<'s>(s: &'s x3d_scene::Scene, def: &str) -> &'s x3d_scene::picking::PickSensor {
    use x3d_scene::runtime::{AnimNode, Behaviour};
    match s.anim_node(def) {
        Some(AnimNode::Behaviour(Behaviour::Pick(p))) => p,
        other => panic!("{def}: {other:?}"),
    }
}

#[test]
fn volume_pick_sensor_uses_the_volume_not_its_box() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes/54_volume_pick.x3d");
    let mut s = x3d_scene::load(&path).unwrap();
    s.advance(0.0);
    // In the tube: picked. In the hole (inside the ring's box, outside the ring): not. A thin wall through
    // the tube with every corner outside it: picked, by its edges.
    let active: Vec<bool> = ["Scan1", "Scan2", "Scan3"].iter().map(|d| pick_sensor(&s, d).active).collect();
    assert_eq!(active, [true, false, true]);
}

#[test]
fn volume_pick_sensor_takes_primitives_and_bounds() {
    let body = |kind: &str, geometry: &str| {
        format!(
            "<PickableGroup DEF='T'><Transform translation='1.2 0 0'><Shape><Box size='1 1 1'/></Shape></Transform></PickableGroup>
             <VolumePickSensor DEF='V' intersectionType='{kind}'>{geometry}<PickableGroup USE='T' containerField='pickTarget'/></VolumePickSensor>"
        )
    };
    // A Sphere of radius 0.8 reaches x = 0.8 > 0.7, the box's near face.
    let mut s = scene(&body("GEOMETRY", "<Sphere containerField='pickingGeometry' radius='0.8'/>"));
    assert!(s.report.unsupported.is_empty(), "{}", s.report);
    s.advance(0.0);
    assert!(pick_sensor(&s, "V").active);
    // A tetrahedron leaning away from the box: its bounds overlap the box, its volume does not.
    let tetra = "<IndexedFaceSet containerField='pickingGeometry' coordIndex='0 2 1 -1 0 1 3 -1 0 3 2 -1 1 2 3'>
                   <Coordinate point='-1 -0.5 -0.5  0.9 -0.9 -0.9  -1 0.5 -0.5  -1 -0.5 0.5'/></IndexedFaceSet>";
    for (kind, picked) in [("BOUNDS", true), ("GEOMETRY", false)] {
        let mut s = scene(&body(kind, tetra));
        s.advance(0.0);
        assert_eq!(pick_sensor(&s, "V").active, picked, "{kind}");
    }
    // An open line set has no volume: warned, picks nothing.
    let mut s = scene(&body(
        "BOUNDS",
        "<LineSet containerField='pickingGeometry' vertexCount='2'><Coordinate point='0 0 0 2 0 0'/></LineSet>",
    ));
    s.advance(0.0);
    assert!(!pick_sensor(&s, "V").active);
    assert!(s.report.warnings.iter().any(|w| w.contains("encloses no volume")), "{}", s.report);
}

#[test]
fn local_fogs_reach_their_siblings_and_below_the_innermost_winning() {
    let s = parse_str(
        "<X3D><Scene>
           <Shape><Box/></Shape>
           <Transform>
             <LocalFog DEF='Outer' color='1 0 0' visibilityRange='20' fogType='EXPONENTIAL'/>
             <Shape><Box/></Shape>
             <Group>
               <LocalFog color='0 1 0' visibilityRange='5'/>
               <Shape><Sphere/></Shape>
             </Group>
             <Group><LocalFog visibilityRange='0'/><Shape><Cone/></Shape></Group>
           </Transform>
           <Shape><Cylinder/></Shape>
         </Scene></X3D>",
    )
    .unwrap();
    let fogs: Vec<_> = s.draws.iter().map(|d| d.fog).collect();
    // A LocalFog with visibilityRange 0 is off: the cone stays in the outer one.
    assert_eq!(fogs, vec![None, Some(0), Some(1), Some(0), None]);
    assert_eq!(s.local_fogs.len(), 2);
    assert!(s.local_fogs[0].exponential && s.local_fogs[0].visibility_range == 20.0);
    assert_eq!(s.local_fogs[1].color, glam::Vec3::new(0.0, 1.0, 0.0));
    assert!(s.report.unsupported.is_empty(), "{:?}", s.report.unsupported);
}

#[test]
fn fog_coordinates_follow_the_points_they_belong_to() {
    let s = parse_str(
        "<X3D><Scene>
           <Shape><IndexedTriangleSet index='0 1 2 2 1 3'>
             <Coordinate point='0 0 0 1 0 0 0 1 0 1 1 0'/><FogCoordinate depth='0 0.25 0.5 1'/>
           </IndexedTriangleSet></Shape>
           <Shape><ElevationGrid xDimension='2' zDimension='2' height='0 1 2 3'>
             <FogCoordinate depth='0.1 0.2 0.3 0.4'/>
           </ElevationGrid></Shape>
           <Shape><IndexedFaceSet coordIndex='0 1 2 -1'>
             <Coordinate point='0 0 0 1 0 0 0 1 0'/><TextureCoordinate3D point='0 0 0 1 0 0 0 1 1'/>
             <FogCoordinate depth='1 1 1'/>
           </IndexedFaceSet></Shape>
         </Scene></X3D>",
    )
    .unwrap();
    let depth_at = |d: usize, p: [f32; 3]| {
        s.draws[d].mesh.vertices.iter().filter(|v| v.position == p).map(|v| v.texcoord[2]).collect::<Vec<_>>()
    };
    assert!(s.draws[0].mesh.fog_coords);
    assert!(depth_at(0, [1.0, 1.0, 0.0]).iter().all(|&d| d == 1.0));
    assert!(depth_at(0, [1.0, 0.0, 0.0]).iter().all(|&d| d == 0.25));
    // ElevationGrid: point (i, j) = (1, 1) has height 3 and the fourth depth.
    assert!(s.draws[1].mesh.fog_coords);
    let corner = depth_at(1, [1.0, 3.0, 1.0]);
    assert!(!corner.is_empty() && corner.iter().all(|&d| (d - 0.4).abs() < 1e-6), "{corner:?}");
    // Beside 3D texture coordinates the depths have nowhere to go.
    assert!(!s.draws[2].mesh.fog_coords);
    assert!(format!("{:?}", s.report.approximated).contains("FogCoordinate"));
}

#[test]
fn local_fog_and_fog_coordinate_are_drawn_in_the_support_table() {
    for name in ["LocalFog", "FogCoordinate"] {
        assert_eq!(x3d_scene::support::static_support(name), x3d_scene::support::Support::Drawn, "{name}");
    }
}

/// A 10 × 4 × 8 room of six thin walls, each with these AcousticProperties.
fn room(props: &str) -> String {
    let wall = |at: &str, size: &str| {
        format!(
            "<Transform translation='{at}'><Shape><Appearance><Material/>{props}</Appearance><Box size='{size}'/></Shape></Transform>"
        )
    };
    format!(
        "<X3D><Scene>{}{}{}{}{}{}<Shape><Box/></Shape></Scene></X3D>",
        wall("0 0 0", "10 0.02 8"),
        wall("0 4 0", "10 0.02 8"),
        wall("-5 2 0", "0.02 4 8"),
        wall("5 2 0", "0.02 4 8"),
        wall("0 2 -4", "10 4 0.02"),
        wall("0 2 4", "10 4 0.02"),
    )
}

#[test]
fn acoustic_properties_give_a_sabine_room() {
    use x3d_scene::sound::Room;
    let s = parse_str(&room("<AcousticProperties absorption='0.2' specular='0.6' diffuse='0.2'/>")).unwrap();
    assert_eq!(s.acoustics.len(), 6, "the plain box at the end has none");
    assert!(s.report.approximated.is_empty(), "echoes are traced now: {}", s.report);
    let r = Room::of(&s).unwrap();
    assert!((r.volume - 10.02 * 4.02 * 8.02).abs() < 0.5, "the box the walls span: {}", r.volume);
    // Both faces of every wall count: about twice 2·(10·4 + 10·8 + 4·8) m².
    assert!((r.area - 2.0 * 2.0 * (40.0 + 80.0 + 32.0)).abs() < 10.0, "{}", r.area);
    let sabine = 0.161 * r.volume / (0.2 * r.area);
    assert!((r.rt60 - sabine).abs() < 1e-3, "{} vs {sabine}", r.rt60);
    assert!((r.wet - 0.64).abs() < 1e-3, "(1 − 0.2) × (0.6 + 0.2): {}", r.wet);
    // Twice the absorption, half the time; refraction lets sound out.
    let harder =
        Room::of(&parse_str(&room("<AcousticProperties absorption='0.4' specular='1' refraction='0.1'/>")).unwrap())
            .unwrap();
    assert!((harder.rt60 * 2.0 - r.rt60).abs() < 1e-3);
    assert!((harder.wet - 0.5).abs() < 1e-3);
    // Nothing absorbs: the longest reverb.
    let live = Room::of(&parse_str(&room("<AcousticProperties specular='1'/>")).unwrap()).unwrap();
    assert_eq!(live.rt60, Room::MAX_RT60);
    assert!(Room::json(Some(live)).starts_with("{\"rt60\":10,"));
    assert_eq!(Room::of(&parse_str(&room("")).unwrap()), None);
    assert_eq!(Room::json(None), "null");
}

#[test]
fn the_acoustic_room_demo_has_a_room() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes/49_acoustic_room.x3d");
    let s = x3d_scene::load(&path).unwrap();
    assert_eq!(s.acoustics.len(), 6, "four stone surfaces, a stone block and a curtain");
    assert_eq!(s.sounds.len(), 1);
    let r = x3d_scene::sound::Room::of(&s).unwrap();
    assert!((0.6..1.0).contains(&r.rt60) && r.wet > 0.6, "{r:?}");
    assert!(s.report.unsupported.is_empty(), "{:?}", s.report.unsupported);
}

/// A one-triangle GLB, built here so the test needs no fixture file.
#[cfg(feature = "gltf")]
fn tiny_glb() -> Vec<u8> {
    let pos: Vec<u8> = [0f32, 0., 0., 3., 0., 0., 0., 0., -3.].iter().flat_map(|x| x.to_le_bytes()).collect();
    let json = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0,"translation":[0,1,0]}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}]}"#;
    let mut j = json.as_bytes().to_vec();
    while j.len() % 4 != 0 {
        j.push(b' ');
    }
    let mut out = b"glTF".to_vec();
    out.extend(2u32.to_le_bytes());
    out.extend(((12 + 8 + j.len() + 8 + pos.len()) as u32).to_le_bytes());
    out.extend((j.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(&j);
    out.extend((pos.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(&pos);
    out
}

#[cfg(feature = "gltf")]
#[test]
fn inline_geometry_reads_glb() {
    let g = tiny_glb();
    let s = scene_dir(
        &[("t.glb", &g)],
        "<Shape><Appearance><Material/></Appearance><InlineGeometry url='\"t.glb\"'/></Shape>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.draws.len(), 1);
    assert_eq!(s.draws[0].mesh.indices.len(), 3);
    assert_eq!(s.draws[0].mesh.bounds.max, glam::Vec3::new(3.0, 1.0, 0.0), "the node's translation is applied");
}

/// Real files: set X3D_GLB_DIR to a folder holding geo-bim's `confluence-features.glb` (IFC, 111 features) and
/// `drillfield.glb` (Drillfield ground, 1 m grid + skirts). Skipped when unset.
#[cfg(feature = "gltf")]
#[test]
fn inline_geometry_reads_geo_bim_glbs() {
    let Ok(dir) = std::env::var("X3D_GLB_DIR") else { return };
    let dir = std::path::Path::new(&dir);
    for (name, tris) in [("confluence-features.glb", 11_292usize), ("drillfield.glb", 242_800)] {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        let p = x3d_scene::gltfmesh::read(&bytes).unwrap();
        assert_eq!(p.faces.len(), tris, "{name}");
        p.validate().unwrap();
    }
}

/// The browser build parses from a string (no folder) and hands files over first: InlineGeometry finds them there.
#[cfg(feature = "gltf")]
#[test]
fn inline_geometry_reads_a_provided_glb_without_a_folder() {
    x3d_scene::spz::provide("provided-ground.glb", tiny_glb());
    let s = x3d_scene::parse_str(
        "<X3D><Scene><Shape><InlineGeometry url='\"provided-ground.glb\"'/></Shape></Scene></X3D>",
    )
    .unwrap();
    assert_eq!(s.draws.len(), 1, "{}", s.report);
    assert_eq!(s.draws[0].mesh.indices.len(), 3);
}
