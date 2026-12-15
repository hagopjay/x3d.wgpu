//! ProximitySensor, VisibilitySensor, TransformSensor, KeySensor and StringSensor, through whole scenes.

use glam::Vec3;
use x3d_scene::envsense::{Key, Viewer};
use x3d_scene::runtime::{AnimNode, Local, Target, Value};
use x3d_scene::{Scene, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

fn translation(s: &Scene, def: &str) -> Vec3 {
    let Some(AnimNode::Target(Target::Transform { nodes, .. })) = s.anim_node(def) else { panic!("{def}") };
    let Local::Trs(t) = s.nodes[nodes[0] as usize].local else { panic!() };
    t.translation
}

fn viewer_at(position: Vec3, look: Vec3) -> Viewer {
    let view = glam::camera::rh::view::look_at_mat4(position, position + look, Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective(0.8, 1.0, 0.1, 100.0);
    let (_, orientation, _) = view.inverse().to_scale_rotation_translation();
    Viewer { position, orientation, view_proj: proj * view }
}

/// Every event the next cascade sends: (DEF, field, value). Clock and other events included.
fn events(s: &mut Scene, t: f64) -> Vec<(String, String, Value)> {
    s.inject("", "", Value::Bool(true), t)
}

const PROXIMITY: &str = "
    <Transform translation='10 0 0'>
      <ProximitySensor DEF='P' size='4 4 4'/>
    </Transform>
    <Transform DEF='Echo'/>
    <ROUTE fromNode='P' fromField='position_changed' toNode='Echo' toField='set_translation'/>
    <ROUTE fromNode='P' fromField='enterTime' toNode='Echo' toField='set_scale'/>";

#[test]
fn proximity_sensor_reports_entry_position_and_exit_in_its_own_space() {
    let mut s = scene(PROXIMITY);
    assert!(s.report.ignored.is_empty() && s.report.unsupported.is_empty(), "{:?}", s.report);

    // Outside the box: nothing.
    s.set_viewer(viewer_at(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z));
    let e = events(&mut s, 1.0);
    assert!(!e.iter().any(|(d, ..)| d == "P"), "{e:?}");

    // Inside: isActive, enterTime, position (local: 10 0 0 is the origin).
    s.set_viewer(viewer_at(Vec3::new(11.0, 0.5, 0.0), Vec3::NEG_Z));
    let e = events(&mut s, 2.0);
    let fields: Vec<&str> = e.iter().filter(|(d, ..)| d == "P").map(|(_, f, _)| f.as_str()).collect();
    assert_eq!(fields, ["isActive", "enterTime", "position", "orientation"]);
    assert_eq!(translation(&s, "Echo"), Vec3::new(1.0, 0.5, 0.0));

    // Standing still: no new position.
    let e = events(&mut s, 3.0);
    assert!(!e.iter().any(|(d, ..)| d == "P"), "{e:?}");

    // Moving inside.
    s.set_viewer(viewer_at(Vec3::new(9.0, 0.0, 1.0), Vec3::NEG_Z));
    s.advance(4.0);
    assert_eq!(translation(&s, "Echo"), Vec3::new(-1.0, 0.0, 1.0));

    // Leaving.
    s.set_viewer(viewer_at(Vec3::new(20.0, 0.0, 0.0), Vec3::NEG_Z));
    let e = events(&mut s, 5.0);
    let p: Vec<_> = e.iter().filter(|(d, ..)| d == "P").map(|(_, f, v)| (f.as_str(), *v)).collect();
    assert_eq!(p[0], ("isActive", Value::Bool(false)));
    assert_eq!(p[1].0, "exitTime");
}

#[test]
fn a_disabled_or_empty_proximity_sensor_stays_quiet() {
    let mut s = scene(
        "<ProximitySensor DEF='Off' size='4 4 4' enabled='false'/><ProximitySensor DEF='Empty'/>
         <Transform DEF='T'/>
         <ROUTE fromNode='Off' fromField='isActive' toNode='T' toField='set_visible'/>
         <ROUTE fromNode='Empty' fromField='isActive' toNode='T' toField='set_visible'/>",
    );
    s.set_viewer(viewer_at(Vec3::ZERO, Vec3::NEG_Z));
    let e = events(&mut s, 1.0);
    assert!(!e.iter().any(|(d, ..)| d == "Off" || d == "Empty"), "{e:?}");
}

#[test]
fn visibility_sensor_follows_the_view_frustum() {
    let mut s = scene(
        "<Transform translation='0 0 -10'><VisibilitySensor DEF='V' size='1 1 1'/></Transform>
         <Transform DEF='T'/>
         <ROUTE fromNode='V' fromField='isActive' toNode='T' toField='set_visible'/>",
    );
    s.set_viewer(viewer_at(Vec3::ZERO, Vec3::NEG_Z));
    let e = events(&mut s, 1.0);
    assert!(e.contains(&("V".into(), "isActive".into(), Value::Bool(true))), "{e:?}");
    // Turned round: it is behind.
    s.set_viewer(viewer_at(Vec3::ZERO, Vec3::Z));
    let e = events(&mut s, 2.0);
    assert!(e.contains(&("V".into(), "isActive".into(), Value::Bool(false))), "{e:?}");
    assert!(e.iter().any(|(d, f, _)| d == "V" && f == "exitTime"));
    // Looking at it from far beyond the far plane.
    s.set_viewer(viewer_at(Vec3::new(0.0, 0.0, 200.0), Vec3::NEG_Z));
    let e = events(&mut s, 3.0);
    assert!(!e.iter().any(|(d, ..)| d == "V"), "{e:?}");
}

#[test]
fn transform_sensor_watches_its_target_move_through_the_box() {
    let mut s = scene(
        "<Transform DEF='Ball' translation='5 0 0'><Shape><Sphere/></Shape></Transform>
         <Transform translation='0 1 0'>
           <TransformSensor DEF='TS' size='2 4 2'><Transform USE='Ball' containerField='targetObject'/></TransformSensor>
         </Transform>
         <Transform DEF='Echo'/>
         <ROUTE fromNode='TS' fromField='position_changed' toNode='Echo' toField='set_translation'/>
         <PositionInterpolator DEF='Move' key='0 1' keyValue='5 0 0 0.5 0 0'/>
         <ROUTE fromNode='Move' fromField='value_changed' toNode='Ball' toField='set_translation'/>",
    );
    assert!(s.report.approximated.is_empty() && s.report.ignored.is_empty(), "{:?}", s.report);
    let e = events(&mut s, 1.0);
    assert!(!e.iter().any(|(d, ..)| d == "TS"), "{e:?}");
    // 22.4.2: the target moved by an event is in the box at that event's timestamp.
    let e = s.inject("Move", "set_fraction", Value::Float(1.0), 2.0);
    assert!(e.contains(&("TS".into(), "isActive".into(), Value::Bool(true))), "{e:?}");
    assert!(
        e.iter().any(|(d, f, v)| d == "TS"
            && f == "enterTime"
            && matches!(v, Value::Time(t) if *t == x3d_scene::runtime::LOAD_TIME + 2.0)),
        "{e:?}"
    );
    // Nothing new the frame after: it was all said then.
    let e = events(&mut s, 3.0);
    assert!(!e.iter().any(|(d, ..)| d == "TS"), "{e:?}");
    // In the sensor's space: the sensor's group is 1 up.
    assert!(translation(&s, "Echo").distance(Vec3::new(0.5, -1.0, 0.0)) < 1e-5);
}

#[test]
fn transform_sensor_without_a_transform_target_is_reported() {
    let s = scene("<TransformSensor DEF='TS' size='1 1 1'><Shape containerField='targetObject'/></TransformSensor>");
    assert!(s.report.approximated.keys().any(|k| k.starts_with("TransformSensor")), "{:?}", s.report);
}

#[test]
fn key_sensor_sends_keys_actions_and_modifiers() {
    let mut s = scene("<KeySensor DEF='K'/>");
    s.key(Key::Shift, true);
    s.key(Key::Char('a'), true);
    s.key(Key::Char('a'), false);
    s.key(Key::Action(Key::UP), true);
    s.key(Key::Action(Key::UP), false);
    s.key(Key::Shift, false);
    let e = events(&mut s, 1.0);
    let k: Vec<(String, Value)> = e.into_iter().filter(|(d, ..)| d == "K").map(|(_, f, v)| (f, v)).collect();
    let names: Vec<&str> = k.iter().map(|(f, _)| f.as_str()).collect();
    assert_eq!(
        names,
        [
            "isActive",
            "shiftKey",
            "keyPress",
            "keyRelease",
            "actionKeyPress",
            "actionKeyRelease",
            "shiftKey",
            "isActive"
        ]
    );
    assert_eq!(s.string(k[2].1), Some("a"));
    assert_eq!(k[4].1, Value::Int(17));
    assert_eq!(k[7].1, Value::Bool(false));
}

#[test]
fn string_sensor_builds_text_and_finishes_on_enter() {
    let mut s = scene("<StringSensor DEF='S'/><StringSensor DEF='NoDelete' deletionAllowed='false'/>");
    for c in "hix".chars() {
        s.key(Key::Char(c), true);
        s.key(Key::Char(c), false);
    }
    s.key(Key::Backspace, true);
    s.key(Key::Enter, true);
    let e = events(&mut s, 1.0);
    let of = |def: &str| -> Vec<(String, Value)> {
        e.iter().filter(|(d, ..)| d == def).map(|(_, f, v)| (f.clone(), *v)).collect()
    };
    let text = |v: Value| s.string(v).unwrap().to_owned();
    let st = of("S");
    assert_eq!(st[0], ("isActive".into(), Value::Bool(true)));
    let entered: Vec<String> = st.iter().filter(|(f, _)| f == "enteredText").map(|(_, v)| text(*v)).collect();
    assert_eq!(entered, ["h", "hi", "hix", "hi"]);
    let fin = st.iter().find(|(f, _)| f == "finalText").unwrap();
    assert_eq!(text(fin.1), "hi");
    assert_eq!(st.last().unwrap(), &("isActive".into(), Value::Bool(false)));
    let nd = of("NoDelete");
    let fin = nd.iter().find(|(f, _)| f == "finalText").unwrap();
    assert_eq!(text(fin.1), "hix");
}

#[test]
fn the_view_rig_runs_navigation_transitions_and_reports_the_end() {
    // 23.4.4: LINEAR over transitionTime, then transitionComplete; TELEPORT lands at the bind.
    let body = |kind: &str| {
        format!(
            "<NavigationInfo DEF='Nav' transitionType='\"{kind}\"' transitionTime='1'/>
             <Viewpoint DEF='A' position='0 0 0'/>
             <Viewpoint DEF='B' position='10 0 0'/>
             <ProximitySensor DEF='P' size='1000 1000 1000'/>
             <WorldInfo><MetadataString name='sync' value='\"Nav\" \"B\" \"P\"'/></WorldInfo>"
        )
    };
    let t0 = x3d_scene::runtime::LOAD_TIME;
    let bind = |s: &mut Scene, t: f64| s.step_traced(t, &[("B".into(), "bind".into(), Value::Bool(true))], None).1;
    let pos = |ev: &[(String, String, Value)]| {
        ev.iter().find_map(|(d, f, v)| match v {
            Value::Vec3(p) if d == "P" && f == "position" => Some(*p),
            _ => None,
        })
    };
    let done = |ev: &[(String, String, Value)]| ev.iter().any(|(d, f, _)| d == "Nav" && f == "transitionComplete");

    let mut s = scene(&body("LINEAR"));
    s.drive_viewer();
    let ev = s.step_traced(t0, &[], None).1;
    assert_eq!(pos(&ev), Some(Vec3::ZERO), "the viewer at load: {ev:?}");
    let ev = bind(&mut s, t0 + 1.0);
    assert!(!done(&ev) && pos(&ev).is_none(), "LINEAR starts where it was: {ev:?}");
    let ev = s.step_traced(t0 + 1.5, &[], None).1;
    assert!(pos(&ev).unwrap().distance(Vec3::new(5.0, 0.0, 0.0)) < 1e-4, "half way: {ev:?}");
    assert!(!done(&ev));
    let ev = s.step_traced(t0 + 2.0, &[], None).1;
    assert!(pos(&ev).unwrap().distance(Vec3::new(10.0, 0.0, 0.0)) < 1e-4 && done(&ev), "{ev:?}");

    let mut s = scene(&body("TELEPORT"));
    s.drive_viewer();
    s.step_traced(t0, &[], None);
    let ev = bind(&mut s, t0 + 1.0);
    assert!(pos(&ev).unwrap().distance(Vec3::new(10.0, 0.0, 0.0)) < 1e-4 && done(&ev), "{ev:?}");
}
