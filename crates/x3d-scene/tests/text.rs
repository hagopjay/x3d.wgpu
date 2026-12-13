//! Text and FontStyle, through whole scenes.

use x3d_scene::envsense::Key;
use x3d_scene::{Scene, Topology, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

#[test]
fn text_draws_two_sided_triangles_and_is_not_reported() {
    let s = scene(
        r#"<Shape><Text string='"Hello" "World"'><FontStyle family='"SANS"' style='BOLD' size='0.5' justify='"MIDDLE" "MIDDLE"'/></Text></Shape>
           <Shape><Text string='"plain"' solid='true'/></Shape>"#,
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    let m = &s.draws[0].mesh;
    assert_eq!(m.topology, Topology::Triangles);
    assert!(!m.solid && s.draws[1].mesh.solid);
    assert!(m.indices.len() > 300, "{} indices", m.indices.len());
    // Centred both ways, two lines of half-unit text.
    let b = m.bounds;
    assert!((b.min.x + b.max.x).abs() < 0.1 && (b.min.y + b.max.y).abs() < 0.3, "{b:?}");
    assert!(b.max.y - b.min.y > 0.7 && b.max.y - b.min.y < 1.2, "{b:?}");
    assert!(m.vertices.iter().all(|v| v.normal == [0.0, 0.0, 1.0] && v.position[2] == 0.0));
}

#[test]
fn screen_font_style_text_is_sized_on_the_screen() {
    let s = scene(r#"<Shape><Text string='"hud"'><ScreenFontStyle pointSize='24'/></Text></Shape>"#);
    assert!(s.report.is_lossless(), "{}", s.report);
    // Built one unit tall; a screen node above it sizes it in pixels (tests/layering_layout.rs).
    let b = s.draws[0].mesh.bounds;
    assert!(b.max.y < 1.0, "{b:?}");
    let node = &s.nodes[s.draws[0].node as usize];
    assert!(matches!(node.local, x3d_scene::runtime::Local::Screen { points: 24.0, layer: 0, .. }));
}

#[test]
fn a_string_sensor_types_into_a_text() {
    let mut s = scene(
        r#"<StringSensor DEF="Typed"/>
           <Shape><Text DEF="Shown" string='"?"'/></Shape>
           <ROUTE fromNode="Typed" fromField="enteredText" toNode="Shown" toField="set_string"/>"#,
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    let filled = |s: &Scene| {
        let m = &s.morphs[0];
        m.vertices.chunks_exact(3).filter(|t| t.iter().any(|v| v.position != [0.0; 3])).count()
    };
    let before = filled(&s);
    assert_eq!(s.morphs[0].vertices.len(), s.draws[0].mesh.vertices.len(), "drawn from the morph's buffer");
    for c in "Wide".chars() {
        s.key(Key::Char(c), true);
    }
    let c = s.advance(1.0);
    assert!(c.morphs);
    let after = filled(&s);
    assert!(after > before * 2, "{before} → {after} triangles");
    let x_max = s.morphs[0].vertices.iter().map(|v| v.position[0]).fold(0.0f32, f32::max);
    assert!(x_max > 2.0, "four letters wide: {x_max}");
}

#[test]
fn a_newline_in_a_string_event_starts_a_line() {
    let mut s = scene(
        r#"<Shape><Text DEF="T" string='"x"'/></Shape>
           <IntegerTrigger DEF="Never"/><ROUTE fromNode="Never" fromField="triggerValue" toNode="T" toField="string"/>"#,
    );
    let v = s.animation.intern("top\nbottom");
    s.inject("T", "string", v, 1.0);
    let ys: Vec<f32> = s.morphs[0].vertices.iter().filter(|v| v.position != [0.0; 3]).map(|v| v.position[1]).collect();
    let lo = ys.iter().copied().fold(f32::MAX, f32::min);
    assert!(lo < -1.0, "a second line below the first: {lo}");
}

#[test]
fn pairs_are_kerned_and_bounds_are_reported() {
    use x3d_scene::runtime::{AnimNode, Target};
    let s = scene(
        r#"<Shape><Text DEF="T" string='"AV" "A"'><FontStyle family='"SANS"' size='2'/></Text></Shape>
           <Shape><Text DEF="U" string='"V"'><FontStyle family='"SANS"' size='2'/></Text></Shape>
           <StringSensor DEF="S"/>
           <ROUTE fromNode="S" fromField="enteredText" toNode="T" toField="string"/>
           <ROUTE fromNode="S" fromField="enteredText" toNode="U" toField="string"/>"#,
    );
    let layout = |def: &str| {
        let Some(AnimNode::Target(Target::Text { layout, .. })) = s.anim_node(def) else { panic!("{def}") };
        layout.clone()
    };
    let (text, lines) = layout("T").bounds();
    let v = layout("U").bounds().1[0];
    assert_eq!(lines.len(), 2);
    // "AV" is narrower than "A" then "V": DejaVu Sans pulls the pair together.
    assert!(lines[0].x < lines[1].x + v.x - 0.05, "{lines:?} {v}");
    assert_eq!(lines[0].y, 2.0);
    assert!((text.y - 4.0).abs() < 1e-5 && text.x == lines[0].x.max(lines[1].x), "{text}");
}
