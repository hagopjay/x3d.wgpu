//! Closing X3D 4.1 coverage: nodes the support table used to call skipped, and the 4.1 additions.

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
    assert!(t.repeat_s);
    assert_eq!(s.report.approximated.len(), 2, "{}", s.report);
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
fn tangents_are_read_past_and_said_so() {
    let s = scene(
        "<Shape><IndexedFaceSet coordIndex='0 1 2'><Coordinate point='0 0 0 1 0 0 0 1 0'/>
           <Tangent vector='1 0 0 1  1 0 0 1  1 0 0 1'/></IndexedFaceSet></Shape>",
    );
    assert_eq!(s.report.approximated.len(), 1, "{}", s.report);
    assert!(s.report.unsupported.is_empty(), "{}", s.report);
}

#[test]
fn the_demo_scenes_load_losslessly() {
    for name in ["50_inline_geometry_fonts.x3d", "51_hanim_pose.x3d"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes").join(name);
        let s = x3d_scene::load(&path).unwrap();
        assert!(s.report.is_lossless(), "{name}: {}", s.report);
    }
}
