//! Geometry2D, the spline / squad interpolators, EaseInEaseOut and TextureBackground, through whole scenes.

use glam::{Quat, Vec3};
use x3d_scene::runtime::{AnimNode, Local, Target};
use x3d_scene::{Scene, Topology, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

fn trs(s: &Scene, def: &str) -> (Vec3, Quat) {
    let Some(AnimNode::Target(Target::Transform { nodes, .. })) = s.anim_node(def) else { panic!("{def}") };
    let Local::Trs(t) = s.nodes[nodes[0] as usize].local else { panic!() };
    (t.translation, t.rotation)
}

#[test]
fn geometry_2d_draws_and_is_not_reported() {
    let s = scene(
        "<Shape><Arc2D radius='2'/></Shape><Shape><ArcClose2D closureType='CHORD'/></Shape>
         <Shape><Circle2D/></Shape><Shape><Disk2D innerRadius='0.5'/></Shape>
         <Shape><Polyline2D lineSegments='0 0 1 1 2 0'/></Shape><Shape><Polypoint2D point='0 0 1 1'/></Shape>
         <Shape><Rectangle2D size='3 1'/></Shape><Shape><TriangleSet2D vertices='0 0 1 0 0 1'/></Shape>
         <Shape><Rectangle2D solid='true'/></Shape>",
    );
    assert!(
        s.report.unsupported.is_empty() && s.report.ignored.is_empty(),
        "{:?} {:?}",
        s.report.unsupported,
        s.report.ignored
    );
    let kinds: Vec<Topology> = s.draws.iter().map(|d| d.mesh.topology).collect();
    use Topology::*;
    assert_eq!(kinds, [Lines, Triangles, Lines, Triangles, Lines, Points, Triangles, Triangles, Triangles]);
    assert!(!s.draws[6].mesh.solid, "2D fills are two-sided by default");
    assert!(s.draws[8].mesh.solid);
    let b = s.draws[6].mesh.bounds;
    assert_eq!((b.min, b.max), (Vec3::new(-1.5, -0.5, 0.0), Vec3::new(1.5, 0.5, 0.0)));
}

#[test]
fn a_spline_carries_a_transform_through_its_keys() {
    let mut s = scene(
        "<Transform DEF='T'/><TimeSensor DEF='C' cycleInterval='4' loop='true'/>
         <SplinePositionInterpolator DEF='P' key='0 0.5 1' keyValue='0 0 0 2 2 0 4 0 0'/>
         <ROUTE fromNode='C' fromField='fraction_changed' toNode='P' toField='set_fraction'/>
         <ROUTE fromNode='P' fromField='value_changed' toNode='T' toField='translation'/>",
    );
    assert!(s.report.ignored.is_empty(), "{:?}", s.report.ignored);
    s.advance(2.0);
    assert!((trs(&s, "T").0 - Vec3::new(2.0, 2.0, 0.0)).length() < 1e-5, "{}", trs(&s, "T").0);
    s.advance(1.0);
    let quarter = trs(&s, "T").0;
    // Curved (Hermite, the middle key's tangent along +x): the straight line would give (1, 1, 0).
    assert!((quarter - Vec3::new(0.75, 1.0, 0.0)).length() < 1e-5, "{quarter}");
}

#[test]
fn scalar_and_2d_splines_and_squad_and_easing() {
    let mut s = scene(
        "<Transform DEF='T'/><Transform DEF='R'/><TimeSensor DEF='C' cycleInterval='1'/>
         <EaseInEaseOut DEF='E' key='0 1' easeInEaseOut='0 1 1 0'/>
         <SplineScalarInterpolator DEF='S' key='0 1' keyValue='0 10'/>
         <SplinePositionInterpolator2D DEF='P2' key='0 1' keyValue='0 0 1 1'/>
         <SquadOrientationInterpolator DEF='Q' key='0 0.5 1' keyValue='0 1 0 0 0 1 0 1 1 0 0 1'/>
         <ScalarInterpolator DEF='Probe' key='0 10' keyValue='0 10'/>
         <ROUTE fromNode='C' fromField='fraction_changed' toNode='E' toField='set_fraction'/>
         <ROUTE fromNode='E' fromField='modifiedFraction_changed' toNode='Q' toField='set_fraction'/>
         <ROUTE fromNode='Q' fromField='value_changed' toNode='R' toField='rotation'/>
         <ROUTE fromNode='C' fromField='fraction_changed' toNode='P2' toField='set_fraction'/>
         <ROUTE fromNode='P2' fromField='value_changed' toNode='T' toField='translation'/>",
    );
    assert!(
        s.report.unsupported.is_empty() && s.report.ignored.is_empty(),
        "{:?} {:?}",
        s.report.unsupported,
        s.report.ignored
    );
    let at = |s: &mut Scene, f: f32| s.inject("E", "set_fraction", x3d_scene::runtime::Value::Float(f), 0.0);
    let ev = at(&mut s, 0.25);
    let eased = ev.iter().find(|e| e.0 == "E").map(|e| e.2);
    let Some(x3d_scene::runtime::Value::Float(f)) = eased else { panic!("{ev:?}") };
    assert!(f < 0.25, "eased in: {f}");
    let ev = at(&mut s, 0.5);
    assert!(matches!(ev.iter().find(|e| e.0 == "Q").map(|e| e.2), Some(x3d_scene::runtime::Value::Rotation(_))));
    let r = trs(&s, "R").1;
    assert!(r.dot(Quat::from_rotation_y(1.0)).abs() > 1.0 - 1e-4, "half way is the middle key: {r}");
    s.inject("P2", "set_fraction", x3d_scene::runtime::Value::Float(0.5), 0.0);
    let (t, _) = trs(&s, "T");
    assert!((t - Vec3::new(0.5, 0.5, 0.0)).length() < 1e-5, "2D spline with two keys and stopped ends: {t}");
}

#[test]
fn texture_background_takes_its_sky_colour() {
    let s = scene("<TextureBackground skyColor='0.2 0.3 0.4'/>");
    assert_eq!(s.background.sky_colors, vec![Vec3::new(0.2, 0.3, 0.4)]);
    assert!(s.report.unsupported.is_empty(), "{:?}", s.report.unsupported);
    let s =
        scene("<TextureBackground><ImageTexture containerField='frontTexture' url='\"a.png\"'/></TextureBackground>");
    // Parsed from a string there is no folder for the image: reported, and the face stays empty.
    assert!(s.background.panorama.iter().all(Option::is_none));
}
