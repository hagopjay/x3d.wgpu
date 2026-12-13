//! CoordinateInterpolator → Coordinate.point: a mesh changes shape, the faces stay.

use glam::Vec3;
use x3d_scene::parse_str;

/// A two-triangle square whose far edge rises from y = 0 to y = 1 over a 2 s loop.
const RISE: &str = "<X3D><Scene>
  <Shape><IndexedFaceSet DEF='Sq' coordIndex='0 1 2 3 -1'><Coordinate DEF='Pts' point='0 0 0, 1 0 0, 1 0 1, 0 0 1'/></IndexedFaceSet></Shape>
  <TimeSensor DEF='Clock' cycleInterval='2' loop='true'/>
  <CoordinateInterpolator DEF='Lift' key='0 1' keyValue='0 0 0, 1 0 0, 1 0 1, 0 0 1,  0 0 0, 1 0 0, 1 1 1, 0 1 1'/>
  <ROUTE fromNode='Clock' fromField='fraction_changed' toNode='Lift' toField='set_fraction'/>
  <ROUTE fromNode='Lift' fromField='value_changed' toNode='Pts' toField='set_point'/>
</Scene></X3D>";

#[test]
fn the_points_follow_the_fraction_and_the_vertex_count_does_not_change() {
    let mut s = parse_str(RISE).unwrap();
    assert_eq!(s.morphs.len(), 1);
    let before = s.morphs[0].vertices.len();
    let changes = s.advance(0.5); // fraction 0.25
    assert!(changes.morphs, "{changes:?}");
    let m = &s.morphs[0];
    assert!((m.points[2] - Vec3::new(1.0, 0.25, 1.0)).length() < 1e-5, "{:?}", m.points);
    assert!((m.points[0] - Vec3::ZERO).length() < 1e-6);
    assert_eq!(m.vertices.len(), before);
    // The tessellated vertices moved too: some vertex is now at y = 0.25.
    assert!(m.vertices.iter().any(|v| (v.position[1] - 0.25).abs() < 1e-5));
    assert_eq!(m.generation, 1);
}

#[test]
fn rows_that_do_not_fit_the_points_are_reported_not_run() {
    let bad = RISE.replace("1 1 1, 0 1 1'", "1 1 1'");
    let mut s = parse_str(&bad).unwrap();
    assert!(s.report.to_string().contains("not run"), "{}", s.report);
    assert!(!s.advance(0.5).morphs);
}

/// A creased 3×3 grid whose middle row folds up 90° halfway through: where smooth vertices split depends on the
/// shape, so without a stable tessellation the vertex count would change mid-animation (found on Blenderizer's G4).
const FOLD: &str = "<X3D><Scene>
  <Shape><IndexedFaceSet DEF='Grid' creaseAngle='0.5' coordIndex='0 1 4 3 -1 1 2 5 4 -1 3 4 7 6 -1 4 5 8 7 -1'>
    <Coordinate DEF='P' point='0 0 0, 1 0 0, 2 0 0, 0 0 1, 1 0 1, 2 0 1, 0 0 2, 1 0 2, 2 0 2'/></IndexedFaceSet></Shape>
  <TimeSensor DEF='T' cycleInterval='1' loop='true'/>
  <CoordinateInterpolator DEF='F' key='0 1'
    keyValue='0 0 0, 1 0 0, 2 0 0, 0 0 1, 1 0 1, 2 0 1, 0 0 2, 1 0 2, 2 0 2,
              0 0 0, 1 0 0, 2 0 0, 0 1 1, 1 1 1, 2 1 1, 0 0 2, 1 0 2, 2 0 2'/>
  <ROUTE fromNode='T' fromField='fraction_changed' toNode='F' toField='set_fraction'/>
  <ROUTE fromNode='F' fromField='value_changed' toNode='P' toField='set_point'/>
</Scene></X3D>";

#[test]
fn a_creased_mesh_keeps_one_vertex_layout_while_it_folds() {
    let mut s = parse_str(FOLD).unwrap();
    assert!(std::sync::Arc::ptr_eq(&s.draws[0].mesh, &s.morphs[0].mesh), "the draw must use the morph's mesh");
    let n = s.morphs[0].mesh.vertices.len();
    for k in 0..=10 {
        assert!(s.morphs[0].blend(k as f32 / 10.0), "fraction {}: the layout changed", k as f32 / 10.0);
        assert_eq!(s.morphs[0].vertices.len(), n);
    }
    // fraction 0 is the Coordinate's own shape: the loaded vertices come back exactly
    assert!(s.morphs[0].blend(0.0));
    for (a, b) in s.morphs[0].mesh.vertices.iter().zip(&s.morphs[0].vertices) {
        assert!((Vec3::from(a.position) - Vec3::from(b.position)).length() < 1e-6);
    }
    // one vertex per corner keeps the layout, so creaseAngle is honoured as written: nothing approximated
    assert!(!s.report.to_string().contains("CoordinateInterpolator"), "{}", s.report);
}

/// The G4 case: no creaseAngle (0, faceted). A flat sheet's coplanar neighbours weld into shared vertices; once it
/// folds they no longer can. With welding, fraction 0 already disagreed with the loaded mesh (936 vs 1040 vertices on
/// G4) and every frame was refused, so the GPU kept drawing the flat sheet.
#[test]
fn a_faceted_flat_sheet_keeps_its_layout_while_it_folds() {
    let mut s = parse_str(&FOLD.replace(" creaseAngle='0.5'", "")).unwrap();
    let n = s.morphs[0].mesh.vertices.len();
    assert_eq!(n, 16, "one vertex per corner: 4 quads x 4 corners");
    for k in 0..=10 {
        assert!(s.morphs[0].blend(k as f32 / 10.0), "fraction {}: the layout changed", k as f32 / 10.0);
        assert_eq!(s.morphs[0].vertices.len(), n);
    }
    assert_eq!(s.morphs[0].generation, 11);
    // faceted at fraction 1 (the middle row lifted to a ridge): each quad's 4 corners share its face normal, and the
    // quad rising to the ridge (face 0) and the one falling from it (face 2) differ: no averaging across the fold
    let nrm: Vec<Vec3> = s.morphs[0].vertices.iter().map(|v| Vec3::from(v.normal)).collect();
    for f in nrm.chunks(4) {
        assert!(f.iter().all(|m| (*m - f[0]).length() < 1e-5), "{f:?}");
    }
    assert!((nrm[0] - nrm[8]).length() > 0.5, "{:?} vs {:?}", nrm[0], nrm[8]);
}
