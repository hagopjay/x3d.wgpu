//! Billboard, ViewpointGroup, LoadSensor, Anchor and Collision.

use glam::{Quat, Vec3};
use x3d_scene::envsense::Viewer;
use x3d_scene::{Link, Scene, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

fn viewer_at(p: Vec3) -> Viewer {
    Viewer { position: p, orientation: Quat::IDENTITY, view_proj: glam::Mat4::IDENTITY }
}

/// Where draw `i`'s local +Z points in the world.
fn facing(s: &Scene, i: usize) -> Vec3 {
    s.draws[i].transform.transform_vector3(Vec3::Z).normalize()
}

#[test]
fn a_billboard_turns_about_its_axis_to_face_the_viewer() {
    let mut s = scene("<Transform translation='2 0 0'><Billboard><Shape><Box/></Shape></Billboard></Transform>");
    assert!(s.report.is_lossless(), "{}", s.report);
    assert!(s.set_viewer(viewer_at(Vec3::new(2.0, 5.0, -10.0))));
    // About Y only: toward the viewer's x and z, not up.
    assert!(facing(&s, 0).distance(Vec3::NEG_Z) < 1e-5, "{}", facing(&s, 0));
    assert!(!s.set_viewer(viewer_at(Vec3::new(2.0, 1.0, -10.0))), "same direction: nothing turns");
    s.set_viewer(viewer_at(Vec3::new(12.0, 0.0, 0.0)));
    assert!(facing(&s, 0).distance(Vec3::X) < 1e-5, "{}", facing(&s, 0));
    // The draw keeps its place.
    assert!(s.draws[0].transform.w_axis.truncate().distance(Vec3::new(2.0, 0.0, 0.0)) < 1e-5);
}

#[test]
fn a_screen_aligned_billboard_turns_whole() {
    let mut s = scene("<Billboard axisOfRotation='0 0 0'><Shape><Box/></Shape></Billboard>");
    let mut v = viewer_at(Vec3::new(0.0, 10.0, 0.0));
    v.orientation = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2); // looking down, up = −Z
    s.set_viewer(v);
    assert!(facing(&s, 0).distance(Vec3::Y) < 1e-5, "{}", facing(&s, 0));
    let up = s.draws[0].transform.transform_vector3(Vec3::Y).normalize();
    assert!(up.distance(Vec3::NEG_Z) < 1e-5, "{up}");
}

#[test]
fn viewpoint_groups_name_and_hide_their_viewpoints() {
    let s = scene(
        r#"<Viewpoint DEF="Home" description="Home"/>
        <ViewpointGroup description="Tour"><Viewpoint description="Door"/>
          <ViewpointGroup description="Secret" displayed="false"><Viewpoint DEF="Vault" description="Vault"/></ViewpointGroup>
        </ViewpointGroup>"#,
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    let names: Vec<(&str, bool)> = s.viewpoints.iter().map(|v| (v.description.as_str(), v.displayed)).collect();
    assert_eq!(names, [("Home", true), ("Tour › Door", true), ("Tour › Secret › Vault", false)]);
    assert_eq!(s.viewpoint_named("Vault"), Some(2));
    assert_eq!(s.viewpoint_named("Tour › Door"), Some(1));
}

#[test]
fn a_load_sensor_says_what_loaded() {
    let mut s = scene(
        r#"<LoadSensor DEF="Ok"><PixelTexture image="1 1 1 255"/><ImageTexture url='"data:image/png;base64,AAAA"'/></LoadSensor>
        <LoadSensor DEF="Missing"><ImageTexture url='"nowhere.png"'/></LoadSensor>
        <Script DEF="S"><field name="a" type="SFBool" accessType="inputOnly"/><field name="b" type="SFBool" accessType="inputOnly"/></Script>
        <ROUTE fromNode="Ok" fromField="isLoaded" toNode="S" toField="a"/>
        <ROUTE fromNode="Missing" fromField="isLoaded" toNode="S" toField="b"/>"#,
    );
    assert!(s.report.ignored.keys().all(|k| !k.starts_with("LoadSensor")), "{}", s.report);
    let events = s.inject("T", "enabled", x3d_scene::runtime::Value::Bool(true), 0.0);
    let loaded = |def: &str| events.iter().find(|(d, f, _)| d == def && f == "isLoaded").map(|e| e.2);
    assert_eq!(loaded("Ok"), Some(x3d_scene::runtime::Value::Bool(true)));
    assert_eq!(loaded("Missing"), Some(x3d_scene::runtime::Value::Bool(false)));
    assert!(events.iter().any(|(d, f, _)| d == "Ok" && f == "loadTime"));
    // Said once.
    assert!(
        s.inject("S", "nothing", x3d_scene::runtime::Value::Bool(true), 1.0).iter().all(|(_, f, _)| f != "isLoaded")
    );
}

#[test]
fn anchors_link_to_viewpoints_files_and_pages() {
    let s = scene(
        r##"<Viewpoint DEF="Far" position="0 0 50"/>
        <Anchor url='"#Far"' description="Go far"><Transform translation="-3 0 0"><Shape><Box/></Shape></Transform></Anchor>
        <Anchor url='"https://example.org/" "other.x3d"' parameter='"target=_blank"'><Shape><Sphere/></Shape></Anchor>
        <Transform translation="3 0 0"><Shape><Cone/></Shape></Transform>"##,
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.anchors.len(), 2);
    assert_eq!(s.anchors[0].links, [Link::Viewpoint("Far".into())]);
    // Parsed from a string: no folder, so the file link is left as written, for a host to follow.
    assert_eq!(s.anchors[1].links, [Link::Web("https://example.org/".into()), Link::Web("other.x3d".into())]);
    assert_eq!(s.anchors[1].parameter, ["target=_blank"]);
    let at = |x: f32| s.anchor_at(Vec3::new(x, 0.0, 10.0), Vec3::NEG_Z).map(|a| a.description.clone());
    assert_eq!(at(-3.0), Some("Go far".into()));
    assert_eq!(at(0.0), Some(String::new()));
    assert_eq!(at(3.0), None, "the cone is outside every Anchor");
    assert_eq!(s.viewpoint_named("Far"), Some(0));
}

#[test]
fn a_collision_proxy_is_not_drawn_and_the_viewer_collides() {
    let mut s = scene(
        r#"<NavigationInfo avatarSize="0.5 1.6 0.75"/>
        <Collision DEF="Wall">
          <Shape><Box size="4 2 0.2"/></Shape>
          <Shape containerField="proxy"><Box size="8 8 8"/></Shape>
        </Collision>
        <TimeSensor DEF="T"/>
        <ROUTE fromNode="Wall" fromField="collideTime" toNode="T" toField="startTime"/>"#,
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.draws.len(), 1, "only the wall is drawn, not its proxy");
    // Outside the proxy (half-size 4) grown by the avatar (0.5): nothing.
    s.set_viewer(viewer_at(Vec3::new(0.0, 0.0, 5.0)));
    let events = s.inject("T", "enabled", x3d_scene::runtime::Value::Bool(true), 0.0);
    assert!(!events.iter().any(|(d, f, _)| d == "Wall" && f == "collideTime"), "{events:?}");
    // Inside it (z = 4.3 < 4 + 0.5): a collision.
    s.set_viewer(viewer_at(Vec3::new(0.0, 0.0, 4.3)));
    let events = s.inject("T", "enabled", x3d_scene::runtime::Value::Bool(true), 1.0);
    assert!(events.iter().any(|(d, f, _)| d == "Wall" && f == "collideTime"), "{events:?}");
}
