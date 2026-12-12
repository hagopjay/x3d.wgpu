//! Hostile and sloppy input, from the December 2026 second-pass audit. A fuzzer mutated the
//! attribute values of every scene in `scenes/` (NaN, infinity, 1e38, empty, wrong counts) and ran
//! load, the event graph, Scripts and a render over each mutant. Nothing panicked; these are the
//! ways a bad number still got through, each pinned here.

use glam::Vec3;
use x3d_scene::{Scene, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

fn finite(s: &Scene) -> bool {
    let b = s.bounds();
    b.min.is_finite() && b.max.is_finite()
}

/// A Script's 0/0 reaches a Transform as NaN. It is dropped at the scene's edge, and the
/// Transform keeps its last good value, instead of poisoning every bound and the camera.
#[cfg(feature = "ecmascript")]
#[test]
fn a_scripts_nan_never_reaches_the_scene() {
    use x3d_scene::ecmascript::JsHost;
    let mut s = scene(
        r#"<TimeSensor DEF="T" cycleInterval="4" loop="true"/>
        <Transform DEF="Out" translation="1 2 3"><Shape><Box/></Shape></Transform>
        <Script DEF="S">
          <field name="set_f" type="SFFloat" accessType="inputOnly"/>
          <field name="out" type="SFVec3f" accessType="outputOnly"/>
          <field name="n" type="SFInt32" accessType="initializeOnly" value="0"/>
          <![CDATA[ecmascript:
            function set_f(f) { n++; out = n < 2 ? new SFVec3f(4, 5, 6) : new SFVec3f(0 / 0, 1, 1 / 0); }
          ]]>
        </Script>
        <ROUTE fromNode="T" fromField="fraction_changed" toNode="S" toField="set_f"/>
        <ROUTE fromNode="S" fromField="out" toNode="Out" toField="set_translation"/>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    s.advance_with(1.0, Some(&mut js));
    let at = |s: &Scene| s.draws[0].transform.transform_point3(Vec3::ZERO);
    assert_eq!(at(&s), Vec3::new(4.0, 5.0, 6.0), "{:?}", js.log);
    s.advance_with(2.0, Some(&mut js));
    assert_eq!(at(&s), Vec3::new(4.0, 5.0, 6.0), "the NaN was dropped: {:?}", js.log);
    assert!(finite(&s));
}

/// A finite scale that overflows once it meets the points (1e38 × 31) would frame the camera on
/// infinity; that box is left out of the scene's bounds.
#[test]
fn an_overflowing_box_is_left_out_of_the_bounds() {
    let s = scene(
        "<Shape><Box/></Shape>
         <Transform scale='1 1 1e38'><Shape><Box size='1 1 31'/></Shape></Transform>",
    );
    assert_eq!(s.draws.len(), 2);
    assert!(finite(&s), "{:?}", s.bounds());
    assert_eq!(s.bounds().size(), Vec3::splat(2.0));
}

/// SFInt32 can be hexadecimal (19776-1 5.3.6), in any SFInt32 or MFInt32 field.
#[test]
fn hex_integers_load() {
    let s = scene(
        "<Switch whichChoice='0x1'><Shape><Box/></Shape><Shape><Sphere/></Shape></Switch>
         <Shape><IndexedFaceSet coordIndex='0x0 0x1 0x2 -1'><Coordinate point='0 0 0 1 0 0 0 1 0'/></IndexedFaceSet></Shape>",
    );
    assert!(s.report.warnings.is_empty(), "{:?}", s.report.warnings);
    assert_eq!(s.draws.len(), 2, "the Sphere and the triangle");
    assert_eq!(s.draws[1].mesh.indices.len(), 3);
}

/// 19776-1 5.3.14: inside an MFString, `\"` is a quote and `\\` a backslash. The old reader split
/// at every quote, so an inline Script with a string literal in its url lost its code.
#[cfg(feature = "ecmascript")]
#[test]
fn an_inline_script_url_keeps_its_escaped_quotes() {
    use x3d_scene::ecmascript::JsHost;
    let mut s = scene(
        r#"<TimeSensor DEF="T" cycleInterval="4" loop="true"/>
        <Transform DEF="Out"><Shape><Box/></Shape></Transform>
        <Script DEF="S" url='"ecmascript: function set_f(f) { out = new SFVec3f(\"a\\\\b \\\"c\\\"\".length, 0, 0); }"'>
          <field name="set_f" type="SFFloat" accessType="inputOnly"/>
          <field name="out" type="SFVec3f" accessType="outputOnly"/>
        </Script>
        <ROUTE fromNode="T" fromField="fraction_changed" toNode="S" toField="set_f"/>
        <ROUTE fromNode="S" fromField="out" toNode="Out" toField="set_translation"/>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    s.advance_with(1.0, Some(&mut js));
    // The JavaScript is  "a\\b \"c\"".length  =  a \ b space " c "  =  7.
    assert_eq!(s.draws[0].transform.transform_point3(Vec3::ZERO), Vec3::new(7.0, 0.0, 0.0), "{:?}", js.log);
}

// ---- UNIT statements (19775-1 4.3.6, 7.2.5.5) ----------------------------------------------
// Before this pass they were read past without a word: a CAD export in millimetres drew 1000×
// too large, and `rotation='0 1 0 90'` in a degree file turned 90 radians.

fn with_units(units: &str, body: &str) -> String {
    format!("<X3D profile='Interchange' version='4.1'><head>{units}</head><Scene>{body}</Scene></X3D>")
}

const MM_DEG: &str = "<unit category='length' name='millimetre' conversionFactor='0.001'/>
    <unit category='angle' name='degree' conversionFactor='0.017453292519943295'/>";

#[test]
fn units_scale_lengths_and_convert_angles() {
    let s = parse_str(&with_units(
        MM_DEG,
        "<Transform translation='2000 0 0' rotation='0 1 0 90'><Shape><Box size='1000 1000 1000'/></Shape></Transform>
         <Viewpoint position='0 0 10000' fieldOfView='60'/><Viewpoint/>
         <NavigationInfo speed='1000' avatarSize='250 1600 750'/>
         <SpotLight cutOffAngle='30' beamWidth='15'/>",
    ))
    .unwrap();
    let b = s.bounds();
    assert!((b.center() - Vec3::new(2.0, 0.0, 0.0)).length() < 1e-4, "{b:?}");
    assert!((b.size() - Vec3::ONE).length() < 1e-4, "a 90° turn keeps the cube square: {b:?}");
    assert!((s.viewpoints[0].position - Vec3::new(0.0, 0.0, 10.0)).length() < 1e-4);
    assert!((s.viewpoints[0].field_of_view - 60f32.to_radians()).abs() < 1e-6);
    assert!((s.viewpoints[1].field_of_view - std::f32::consts::FRAC_PI_4).abs() < 1e-6, "defaults are radians already");
    assert!((s.navigation.speed - 1.0).abs() < 1e-6);
    match s.lights[0].local {
        x3d_scene::LightKind::Spot { cut_off_angle, beam_width, .. } => {
            assert!(
                (cut_off_angle - 30f32.to_radians()).abs() < 1e-6 && (beam_width - 15f32.to_radians()).abs() < 1e-6
            );
        }
        ref k => panic!("{k:?}"),
    }
    assert!(s.report.approximated.keys().any(|k| k.starts_with("UNIT length")), "{:?}", s.report.approximated);
}

/// The root scale is a node of the transform tree, so it survives the runtime recomputing world
/// matrices, and interpolated values stay in the file's unit.
#[test]
fn units_hold_while_animating() {
    let mut s = parse_str(&with_units(
        MM_DEG,
        "<Transform DEF='X'><Shape><Box size='1000 1000 1000'/></Shape></Transform>
         <TimeSensor DEF='T' cycleInterval='2' loop='true'/>
         <PositionInterpolator DEF='P' key='0 1' keyValue='0 0 0, 4000 0 0'/>
         <ROUTE fromNode='T' fromField='fraction_changed' toNode='P' toField='set_fraction'/>
         <ROUTE fromNode='P' fromField='value_changed' toNode='X' toField='set_translation'/>",
    ))
    .unwrap();
    s.advance(0.5);
    s.advance(1.0);
    // Half a cycle: 2000 mm = 2 m (4000 if the root scale had been lost).
    let at = s.draws[0].transform.transform_point3(Vec3::ZERO);
    assert!((at - Vec3::new(2.0, 0.0, 0.0)).length() < 1e-3, "{at}");
    assert!((s.bounds().size() - Vec3::ONE).length() < 1e-4);
}

/// Each file's units are its own: an Inline in millimetres inside a file in metres, and one in
/// metres inside a file in millimetres, both come out a metre wide.
#[test]
fn inlines_keep_their_own_units() {
    let dir = std::env::temp_dir().join(format!("x3d-units-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mm = "<unit category='length' name='millimetre' conversionFactor='0.001'/>";
    std::fs::write(dir.join("mm.x3d"), with_units(mm, "<Shape><Box size='1000 1000 1000'/></Shape>")).unwrap();
    std::fs::write(dir.join("m.x3d"), with_units("", "<Shape><Box size='1 1 1'/></Shape>")).unwrap();
    std::fs::write(
        dir.join("outer_m.x3d"),
        with_units("", "<Transform translation='3 0 0'><Inline url='\"mm.x3d\"'/></Transform>"),
    )
    .unwrap();
    std::fs::write(
        dir.join("outer_mm.x3d"),
        with_units(mm, "<Transform translation='3000 0 0'><Inline url='\"m.x3d\"'/></Transform>"),
    )
    .unwrap();
    for f in ["outer_m.x3d", "outer_mm.x3d"] {
        let mut s = x3d_scene::load(dir.join(f)).unwrap();
        for _ in 0..2 {
            let b = s.bounds();
            assert!((b.size() - Vec3::ONE).length() < 1e-4, "{f}: {b:?}");
            assert!((b.center() - Vec3::new(3.0, 0.0, 0.0)).length() < 1e-4, "{f}: {b:?}");
            s.advance(1.0); // and again after the runtime recomputes the world matrices
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bad_unit_statements_are_reported() {
    let s = parse_str(&with_units(
        "<unit category='length' name='zero' conversionFactor='0'/>
         <unit category='length' name='cm' conversionFactor='0.01'/>
         <unit category='length' name='again' conversionFactor='0.5'/>
         <unit category='colour' name='x' conversionFactor='2'/>",
        "<Shape><Box size='100 100 100'/></Shape>",
    ))
    .unwrap();
    assert_eq!(s.report.warnings.len(), 3, "{:?}", s.report.warnings);
    assert!((s.bounds().size() - Vec3::ONE).length() < 1e-4, "the first good one counts: {:?}", s.bounds());
}

// ---- DEF / USE (19775-1 4.4.3) -------------------------------------------------------------

/// A name DEFed twice: each USE takes the nearest DEF before it. The loader kept only the last,
/// so a USE between the two drew the later node.
#[test]
fn a_use_takes_the_nearest_def_before_it() {
    let s = scene(
        "<Shape DEF='S'><Box size='1 1 1'/></Shape>
         <Transform translation='5 0 0'><Shape USE='S'/></Transform>
         <Shape DEF='S'><Sphere radius='3'/></Shape>
         <Transform translation='-5 0 0'><Shape USE='S'/></Transform>",
    );
    let b = s.bounds();
    assert_eq!((b.min.x, b.max.x), (-8.0, 5.5), "a box at +5, a sphere at -5: {b:?}");
    assert!(s.report.warnings.iter().any(|w| w.contains("DEF 'S' names 2 nodes")), "{:?}", s.report.warnings);
}

/// A USE inside its own DEF is a cycle. It used to end the load ("nested deeper than 256 levels");
/// now that one USE is left out, and so is anything nested deeper than the limit.
#[test]
fn a_use_cycle_and_deep_nesting_lose_only_themselves() {
    let s = scene(
        "<Transform DEF='A'><Shape><Box/></Shape><Transform translation='1 0 0'><Transform USE='A'/></Transform></Transform>",
    );
    assert_eq!(s.draws.len(), 1);
    assert!(s.report.warnings.iter().any(|w| w.contains("a cycle")), "{:?}", s.report.warnings);

    let n = 300;
    let deep = format!("{}<Shape><Box/></Shape>{}", "<Group>".repeat(n), "</Group>".repeat(n));
    let s = scene(&format!("<Shape><Sphere/></Shape>{deep}"));
    assert_eq!(s.draws.len(), 1, "the sphere still draws");
    assert_eq!(s.report.warnings.len(), 1, "{:?}", s.report.warnings);
    let strict = x3d_scene::LoadOptions { strict: true, ..Default::default() };
    assert!(x3d_scene::parse_str_with(&format!("<X3D><Scene>{deep}</Scene></X3D>"), &strict).is_err());
}

/// A ROUTE naming a DEF that does not exist says which name, not "ROUTE from ?".
#[test]
fn a_route_to_a_missing_def_names_it() {
    let s = scene(
        "<TimeSensor DEF='T'/><Transform DEF='X'/>
         <ROUTE fromNode='T' fromField='fraction_changed' toNode='Nope' toField='set_x'/>
         <ROUTE fromNode='T' fromField='fraction_changed' toNode='X' toField='set_scale'/>",
    );
    assert_eq!(s.report.warnings[0], "ROUTE T.fraction_changed → Nope.set_x: no DEF named 'Nope'");
    // 4.4.8.2: the second joins an SFFloat to an SFVec3f, which the far end could not use.
    assert_eq!(
        s.report.warnings[1],
        "ROUTE T.fraction_changed (SFFloat) → X.set_scale (SFVec3f): the types differ; not followed"
    );
    assert_eq!(s.report.stats.routes, 0);
}

/// Types are known from a Script's own field declarations too, and a pair the cascade carries
/// anyway (an SFString into an MFString) is followed with a warning rather than refused.
#[test]
fn route_types_come_from_script_fields() {
    let s = scene(
        "<TimeSensor DEF='T'/><Transform DEF='X'><Shape><Text DEF='Txt'/></Shape></Transform>
         <Script DEF='S'><field name='out' type='SFRotation' accessType='outputOnly'/>
           <field name='label' type='SFString' accessType='outputOnly'/>
           <field name='set_t' type='SFTime' accessType='inputOnly'/>
           <![CDATA[ecmascript: function set_t(t) {} ]]></Script>
         <ROUTE fromNode='S' fromField='out' toNode='X' toField='set_translation'/>
         <ROUTE fromNode='S' fromField='out' toNode='X' toField='set_rotation'/>
         <ROUTE fromNode='S' fromField='label' toNode='Txt' toField='set_string'/>
         <ROUTE fromNode='T' fromField='fraction_changed' toNode='S' toField='set_t'/>
         <ROUTE fromNode='T' fromField='cycleTime' toNode='S' toField='set_t'/>",
    );
    let w = &s.report.warnings;
    assert!(
        w.iter().any(|w| w.contains("S.out (SFRotation) → X.set_translation (SFVec3f): the types differ")),
        "{w:?}"
    );
    assert!(
        w.iter().any(|w| w.contains("S.label (SFString) → Txt.set_string (MFString): X3D wants one type; followed")),
        "{w:?}"
    );
    assert!(w.iter().any(|w| w.contains("T.fraction_changed (SFFloat) → S.set_t (SFTime): the types differ")), "{w:?}");
    assert_eq!(w.len(), 3, "{w:?}");
    assert_eq!(s.report.stats.routes, 3, "rotation, string and cycleTime");
}

/// 19775-1 25.4.3: LOD distances are in the LOD's own coordinates, scaling included. The ranges
/// were compared with world distances, so an LOD under a scale (or in a millimetre file) switched
/// at the wrong distance.
#[test]
fn lod_ranges_scale_with_their_coordinate_system() {
    for (wrap, close) in [("<Transform scale='0.001 0.001 0.001'>", "</Transform>"), ("", "")] {
        let body = format!("{wrap}<LOD range='5000'><Shape><Box/></Shape><Shape><Sphere/></Shape></LOD>{close}");
        let s = if wrap.is_empty() {
            parse_str(&with_units("<unit category='length' name='mm' conversionFactor='0.001'/>", &body)).unwrap()
        } else {
            scene(&body)
        };
        let tag = s.draws[0].lod.first().expect("an LOD level");
        // 5000 mm is 5 m: at 4 m the near level shows, at 6 m the far one.
        assert!(tag.active(Vec3::new(0.0, 0.0, 4.0)), "{:?}", tag.range);
        assert!(!tag.active(Vec3::new(0.0, 0.0, 6.0)), "{:?}", tag.range);
    }
}

// ---- PROTO --------------------------------------------------------------------------------

/// Two instances of one PROTO with DEFs inside its body: each instance's DEFs are its own, events
/// into an interface field reach the node it IS-connects to, and an MFNode field brings children.
#[test]
fn proto_instances_keep_their_own_insides() {
    let mut s = scene(
        r#"<ProtoDeclare name='Ball'>
 <ProtoInterface>
  <field name='color' type='SFColor' accessType='inputOutput' value='1 0 0'/>
  <field name='pos' type='SFVec3f' accessType='inputOutput' value='0 0 0'/>
  <field name='kids' type='MFNode' accessType='inputOutput'/>
 </ProtoInterface>
 <ProtoBody>
  <Transform DEF='T'>
   <IS><connect nodeField='translation' protoField='pos'/><connect nodeField='children' protoField='kids'/></IS>
   <Shape><Appearance><Material DEF='M'><IS><connect nodeField='diffuseColor' protoField='color'/></IS></Material></Appearance><Sphere radius='0.5'/></Shape>
  </Transform>
 </ProtoBody>
</ProtoDeclare>
<ProtoInstance name='Ball' DEF='A'><fieldValue name='pos' value='-3 0 0'/><fieldValue name='kids'><Shape><Box size='0.2 0.2 0.2'/></Shape></fieldValue></ProtoInstance>
<ProtoInstance name='Ball' DEF='B'><fieldValue name='pos' value='3 0 0'/><fieldValue name='color' value='0 0 1'/></ProtoInstance>
<TimeSensor DEF='Clk' cycleInterval='2' loop='true'/>
<ColorInterpolator DEF='CI' key='0 1' keyValue='0 1 0 0 1 0'/>
<PositionInterpolator DEF='PI' key='0 1' keyValue='0 5 0 0 5 0'/>
<ROUTE fromNode='Clk' fromField='fraction_changed' toNode='CI' toField='set_fraction'/>
<ROUTE fromNode='Clk' fromField='fraction_changed' toNode='PI' toField='set_fraction'/>
<ROUTE fromNode='CI' fromField='value_changed' toNode='A' toField='set_color'/>
<ROUTE fromNode='PI' fromField='value_changed' toNode='B' toField='set_pos'/>"#,
    );
    assert_eq!(s.draws.len(), 3, "two balls and the box passed in as kids");
    s.advance(0.5);
    s.advance(1.0);
    let ball = |s: &Scene, x: f32| {
        s.draws
            .iter()
            .find(|d| d.mesh.vertices.len() > 24 && (d.transform.transform_point3(Vec3::ZERO).x - x).abs() < 1e-3)
            .unwrap_or_else(|| panic!("no ball at x={x}"))
            .clone()
    };
    // B's pos was routed to (0, 5, 0).
    let (a, b) = (ball(&s, -3.0), ball(&s, 0.0));
    assert_eq!(a.material.diffuse, Vec3::new(0.0, 1.0, 0.0), "A's color was routed green");
    assert_eq!(b.material.diffuse, Vec3::new(0.0, 0.0, 1.0), "B keeps its own fieldValue");
    assert_eq!(b.transform.transform_point3(Vec3::ZERO), Vec3::new(0.0, 5.0, 0.0));
    assert_eq!(a.transform.transform_point3(Vec3::ZERO).y, 0.0, "A's T is not B's T");
}

/// X3D wants primitive sizes above 0. A negative one turned the shape inside out (its normals
/// pointing in, so it lit and culled from the inside); it is drawn at its size, with a warning.
#[test]
fn negative_primitive_sizes_are_not_drawn_inside_out() {
    let s = scene(
        "<Shape><Sphere radius='-2'/></Shape><Transform translation='9 0 0'><Shape><Box size='-1 2 2'/></Shape></Transform>",
    );
    assert_eq!(s.report.warnings.len(), 2, "{:?}", s.report.warnings);
    let m = &s.draws[0].mesh;
    // Every normal points away from the centre, as on a sphere of radius 2.
    assert!(m.vertices.iter().all(|v| Vec3::from(v.position).dot(Vec3::from(v.normal)) > 1.9), "inside out");
    assert_eq!(s.draws[1].world_bounds().size(), Vec3::new(1.0, 2.0, 2.0));
}
