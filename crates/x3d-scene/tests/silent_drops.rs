//! The loss report counts every node it does not draw (found by the 260-node audit).

use x3d_scene::parse_str;

fn scene(body: &str) -> x3d_scene::Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

#[test]
fn unseen_children_of_an_appearance_are_counted() {
    let s = scene("<Shape><Appearance><FillProperties filled='false'/></Appearance><Box/></Shape>");
    assert_eq!(s.report.unsupported.get("FillProperties"), Some(&1));
}

#[test]
fn sensors_and_chasers_are_counted_as_not_run() {
    // (PositionChaser runs now: X3D 4 Followers. The array followers still do not.)
    let s = scene("<TouchSensor/><CoordinateChaser/><Shape><Box/></Shape>");
    assert!(s.report.ignored.keys().any(|k| k.starts_with("TouchSensor ")));
    assert!(s.report.ignored.keys().any(|k| k.starts_with("CoordinateChaser ")));
}

#[test]
fn nodes_the_loader_already_reports_are_not_counted_twice() {
    let s = scene("<Shape><NurbsCurve controlPoint='0 0 0 1 1 0'/></Shape>");
    assert_eq!(s.report.unsupported.get("NurbsCurve"), Some(&1));
}

#[test]
fn supported_scenes_stay_lossless() {
    let s = scene("<Shape><Appearance><Material/></Appearance><Box/></Shape>");
    assert!(s.report.is_lossless());
}
