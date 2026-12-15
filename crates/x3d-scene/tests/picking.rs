//! Pick sensors and PickableGroup, through whole scenes.

use glam::Vec3;
use x3d_scene::picking::PickSensor;
use x3d_scene::runtime::{AnimNode, Behaviour, Value};
use x3d_scene::{Scene, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

fn sensor<'s>(s: &'s Scene, def: &str) -> &'s PickSensor {
    match s.anim_node(def) {
        Some(AnimNode::Behaviour(Behaviour::Pick(p))) => p,
        other => panic!("{def}: {other:?}"),
    }
}

const TARGETS: &str = "
<PickableGroup DEF='Wall' objectType='\"wall\"'><Transform translation='2 0 0'><Shape><Box size='1 4 4'/></Shape></Transform></PickableGroup>
<PickableGroup DEF='Ghost' pickable='false'><Transform translation='0.5 0 0'><Shape><Box size='0.2 4 4'/></Shape></Transform></PickableGroup>
<PickableGroup DEF='Crates' objectType='\"crate\"'><Transform translation='4 0 0'><Shape><Box size='1 1 1'/></Shape></Transform></PickableGroup>";

fn laser(attrs: &str) -> String {
    format!(
        "{TARGETS}<Transform DEF='Turret'>
           <LinePickSensor DEF='Laser' intersectionType='GEOMETRY' {attrs}>
             <IndexedLineSet containerField='pickingGeometry' coordIndex='0 1'><Coordinate point='0 0 0, 10 0 0'/></IndexedLineSet>
             <PickableGroup USE='Wall' containerField='pickTarget'/>
             <PickableGroup USE='Ghost' containerField='pickTarget'/>
             <PickableGroup USE='Crates' containerField='pickTarget'/>
           </LinePickSensor>
         </Transform>
         <BooleanFilter DEF='Seen'/>
         <ROUTE fromNode='Laser' fromField='isActive' toNode='Seen' toField='set_boolean'/>"
    )
}

#[test]
fn a_line_finds_the_closest_surface_and_skips_unpickable_groups() {
    let mut s = scene(&laser(""));
    assert!(s.report.is_lossless(), "{}", s.report);
    assert!(!sensor(&s, "Laser").active);
    s.advance(0.0);
    let p = sensor(&s, "Laser");
    assert!(p.active);
    // The ghost at x = 0.5 is not pickable. CLOSEST picks the nearest *object* (38.4.1), the wall,
    // with both its crossings: the near face at x = 1.5, then the far face at 2.5.
    assert_eq!(p.picked.len(), 2, "{:?}", p.picked);
    assert!(p.picked[0].abs_diff_eq(Vec3::new(1.5, 0.0, 0.0), 1e-5), "{:?}", p.picked);
    assert!(p.picked[1].abs_diff_eq(Vec3::new(2.5, 0.0, 0.0), 1e-5), "{:?}", p.picked);
    assert!(p.normals[0].abs_diff_eq(Vec3::NEG_X, 1e-5), "{:?}", p.normals);
    assert!(p.normals[1].abs_diff_eq(Vec3::X, 1e-5), "{:?}", p.normals);
}

#[test]
fn all_sorted_reports_every_hit_in_order() {
    let mut s = scene(&laser("sortOrder='ALL_SORTED'"));
    s.advance(0.0);
    let x: Vec<f32> = sensor(&s, "Laser").picked.iter().map(|p| p.x).collect();
    assert_eq!(x.len(), 4, "{x:?}");
    for (got, want) in x.iter().zip([1.5, 2.5, 3.5, 4.5]) {
        assert!((got - want).abs() < 1e-5, "{x:?}");
    }
}

#[test]
fn object_types_filter_targets() {
    let mut s = scene(&laser("sortOrder='ALL' objectType='\"crate\"'"));
    s.advance(0.0);
    let p = sensor(&s, "Laser");
    assert_eq!(p.picked.len(), 2, "only the crate's two faces: {:?}", p.picked);
    assert!(p.picked.iter().all(|q| q.x > 3.0));
}

#[test]
fn picked_points_are_in_the_sensors_space_and_follow_it() {
    let mut s = scene(&format!(
        "{}<OrientationInterpolator DEF='Aim' key='0 1' keyValue='0 1 0 0, 0 1 0 3.14159265'/>
         <ROUTE fromNode='Aim' fromField='value_changed' toNode='Turret' toField='set_rotation'/>",
        laser("")
    ));
    s.advance(0.0);
    assert!(sensor(&s, "Laser").active);
    // Turned round, the laser points down −X where nothing is.
    s.inject("Aim", "set_fraction", x3d_scene::runtime::Value::Float(1.0), 0.0);
    s.advance(0.1);
    assert!(!sensor(&s, "Laser").active);
}

#[test]
fn bounds_picking_uses_the_box() {
    let mut s = scene(
        "<Group DEF='Ball'><Shape><Sphere radius='1'/></Shape></Group>
         <PointPickSensor DEF='Dots' sortOrder='ALL'>
           <PointSet containerField='pickingGeometry'><Coordinate point='0.9 0.9 0.9, 0 0 0, 3 0 0'/></PointSet>
           <Group USE='Ball' containerField='pickTarget'/>
         </PointPickSensor>
         <PointPickSensor DEF='Exact' sortOrder='ALL' intersectionType='GEOMETRY'>
           <PointSet containerField='pickingGeometry'><Coordinate point='0.9 0.9 0.9, 0 0 0, 3 0 0'/></PointSet>
           <Group USE='Ball' containerField='pickTarget'/>
         </PointPickSensor>
         <BooleanFilter DEF='F'/>
         <ROUTE fromNode='Dots' fromField='isActive' toNode='F' toField='set_boolean'/>
         <ROUTE fromNode='Exact' fromField='isActive' toNode='F' toField='set_boolean'/>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    s.advance(0.0);
    // The corner point is inside the sphere's box, not the sphere.
    assert_eq!(sensor(&s, "Dots").picked.len(), 2);
    assert_eq!(sensor(&s, "Exact").picked, vec![Vec3::ZERO]);
}

#[test]
fn a_primitive_overlaps_what_it_touches() {
    let s_for = |x: f32| {
        let mut s = scene(&format!(
            "<Group DEF='Block'><Shape><Box size='2 2 2'/></Shape></Group>
             <Transform translation='{x} 0 0'>
               <PrimitivePickSensor DEF='Bumper' intersectionType='GEOMETRY'>
                 <Sphere containerField='pickingGeometry' radius='0.5'/>
                 <Group USE='Block' containerField='pickTarget'/>
               </PrimitivePickSensor>
             </Transform>
             <BooleanFilter DEF='F'/><ROUTE fromNode='Bumper' fromField='isActive' toNode='F' toField='set_boolean'/>"
        ));
        s.advance(0.0);
        sensor(&s, "Bumper").active
    };
    assert!(s_for(0.0), "inside the block");
    assert!(s_for(1.4), "the ball pokes into a face, between its corners");
    assert!(!s_for(3.0));
}

#[test]
fn an_unrouted_pick_sensor_is_counted() {
    let s = scene(&format!(
        "{TARGETS}<LinePickSensor><IndexedLineSet coordIndex='0 1'><Coordinate point='0 0 0, 1 0 0'/></IndexedLineSet></LinePickSensor>"
    ));
    assert!(s.report.ignored.keys().any(|k| k.starts_with("LinePickSensor")), "{:?}", s.report.ignored);
}

#[test]
fn set_pickable_and_new_points_take_effect_at_the_next_frame() {
    // 38.2.2: what a frame sets up is reported at the start of the next one.
    let x3d = "
        <PickableGroup DEF='PG'><Transform DEF='Box'><Shape><Box size='2 2 2'/></Shape></Transform></PickableGroup>
        <PointPickSensor DEF='S' intersectionType='BOUNDS' sortOrder='ALL'>
          <PointSet containerField='pickingGeometry'><Coordinate DEF='Pts' point='0 0 0'/></PointSet>
          <PickableGroup USE='PG' containerField='pickTarget'/>
        </PointPickSensor>
        <WorldInfo><MetadataString name='sync' value='\"PG\" \"Pts\" \"S\"'/></WorldInfo>";
    let mut s = scene(x3d);
    let t0 = x3d_scene::runtime::LOAD_TIME;
    let (_, ev) = s.step_traced(t0, &[], None);
    assert!(ev.iter().any(|(d, f, v)| d == "S" && f == "isActive" && *v == Value::Bool(true)), "{ev:?}");
    // Not pickable any more: inactive from the next frame, and pickedPoint cleared.
    let (_, ev) = s.step_traced(t0 + 0.1, &[("PG".into(), "pickable".into(), Value::Bool(false))], None);
    assert!(!ev.iter().any(|(d, f, _)| d == "S" && f == "isActive"), "same frame: {ev:?}");
    let (_, ev) = s.step_traced(t0 + 0.2, &[], None);
    assert!(ev.iter().any(|(d, f, v)| d == "S" && f == "isActive" && *v == Value::Bool(false)), "{ev:?}");
    assert!(ev.iter().any(|(d, f, _)| d == "S" && f == "pickedPoint"), "cleared: {ev:?}");
    // Pickable again, and the point moved out of the box: still nothing.
    s.animation.pool.lists.clear();
    let far = s.animation.pool.list(x3d_scene::runtime::List::Vec3(vec![Vec3::new(5.0, 0.0, 0.0)]));
    let sends = [("PG".into(), "pickable".into(), Value::Bool(true)), ("Pts".into(), "point".into(), far)];
    s.step_traced(t0 + 0.3, &sends, None);
    let (_, ev) = s.step_traced(t0 + 0.4, &[], None);
    assert!(!ev.iter().any(|(d, f, _)| d == "S" && f == "isActive"), "{ev:?}");
}
