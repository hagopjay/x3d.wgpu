//! GeoLOD: root tiles, children streamed in when the viewer comes near, and nested tiles.

use std::path::{Path, PathBuf};

use glam::{Quat, Vec3};
use x3d_scene::envsense::Viewer;
use x3d_scene::geolod::Tiles;

/// A tile: a 3×3 GeoElevationGrid over `size` degrees from (`lat`, `lon`), with its own GeoLOD of four
/// children when `children` names them.
fn tile(lat: f64, lon: f64, size: f64, height: f64, lod: &str) -> String {
    let s = size / 2.0;
    let shape = format!(
        "<Shape containerField='rootNode'><Appearance><Material/></Appearance>
           <GeoElevationGrid geoGridOrigin='{lat} {lon} 0' xDimension='3' zDimension='3' xSpacing='{s}' zSpacing='{s}'
             height='{h} {h} {h} {h} {h} {h} {h} {h} {h}'/></Shape>",
        h = height
    );
    // A tile with children of its own is its GeoLOD's root.
    let body = if lod.is_empty() { shape } else { lod.replace("/>", &format!(">{shape}</GeoLOD>")) };
    format!("<X3D><Scene>{body}</Scene></X3D>")
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("x3d-geolod-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A two-level tree over 0.02° at the equator: root, four children, and under the first child four
/// grandchildren. `range` is written when given.
fn write_tree(dir: &Path, range: Option<f32>) -> PathBuf {
    let r = range.map(|r| format!("range='{r}'")).unwrap_or_default();
    let quads = [(0.0, 0.0), (0.0, 0.01), (0.01, 0.0), (0.01, 0.01)];
    for (k, (la, lo)) in quads.iter().enumerate() {
        let inner = if k == 0 {
            format!(
                "<GeoLOD DEF='Inner' center='0.005 0.005 0' {r} child1Url='\"g1.x3d\"' child2Url='\"g2.x3d\"'
                   child3Url='\"g3.x3d\"' child4Url='\"g4.x3d\"'/>"
            )
        } else {
            String::new()
        };
        std::fs::write(dir.join(format!("c{}.x3d", k + 1)), tile(*la, *lo, 0.01, 10.0, &inner)).unwrap();
        let (gla, glo) = (la / 2.0, lo / 2.0);
        std::fs::write(dir.join(format!("g{}.x3d", k + 1)), tile(gla, glo, 0.005, 20.0, "")).unwrap();
    }
    let root = format!(
        "<X3D><Scene>
           <GeoOrigin geoCoords='0.01 0.01 0' rotateYUp='true'/>
           <GeoViewpoint DEF='Far' position='0.01 0.01 50000' orientation='1 0 0 -1.5707963'/>
           <GeoLOD DEF='Top' center='0.01 0.01 0' {r} child1Url='\"c1.x3d\"' child2Url='\"c2.x3d\"'
             child3Url='\"c3.x3d\"' child4Url='\"c4.x3d\"'>
             <Shape containerField='rootNode'><Appearance><Material/></Appearance>
               <GeoElevationGrid geoGridOrigin='0 0 0' xDimension='2' zDimension='2' xSpacing='0.02' zSpacing='0.02'
                 height='0 0 0 0'/></Shape>
           </GeoLOD>
           <Switch DEF='Level' whichChoice='0'><Group/><Group/></Switch>
           <ROUTE fromNode='Top' fromField='level_changed' toNode='Level' toField='set_whichChoice'/>
         </Scene></X3D>"
    );
    let path = dir.join("root.x3d");
    std::fs::write(&path, root).unwrap();
    path
}

fn viewer(at: Vec3) -> Viewer {
    let view = glam::camera::rh::view::look_at_mat4(at, at + Vec3::NEG_Y, Vec3::NEG_Z);
    let proj = glam::camera::rh::proj::directx::perspective(0.8, 16.0 / 9.0, 0.1, 1e6);
    Viewer { position: at, orientation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2), view_proj: proj * view }
}

fn shown(s: &x3d_scene::Scene) -> usize {
    s.draws.iter().filter(|d| s.switched_on(&d.switches)).count()
}

#[test]
fn far_away_only_the_root_is_loaded() {
    let dir = folder("far");
    let s = x3d_scene::load(write_tree(&dir, Some(2000.0))).unwrap();
    assert_eq!(s.geo_lods.len(), 1);
    assert!(matches!(s.geo_lods[0].tiles, Tiles::Idle));
    assert_eq!((s.draws.len(), shown(&s)), (1, 1));
}

#[test]
fn coming_near_streams_the_children_in_without_waiting() {
    let dir = folder("near");
    let mut s = x3d_scene::load(write_tree(&dir, Some(2000.0))).unwrap();
    s.set_viewer(viewer(Vec3::new(0.0, 1500.0, 0.0)));
    let mut scene_changed = false;
    let mut level = None;
    for k in 0..400 {
        let c = s.advance(f64::from(k) * 0.01);
        scene_changed |= c.scene;
        if s.geo_lods[0].level == 1 {
            level = Some(k);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(level.is_some() && scene_changed, "children arrive and the renderer is told");
    // Root hidden, four children shown; the first child's own GeoLOD is idle (1500 m above, range 2000 m,
    // but its centre is ~790 m off: within range, so it starts loading next).
    assert_eq!(s.draws.len(), 5);
    assert_eq!(s.geo_lods.len(), 2, "the first child's GeoLOD joined");
    assert_eq!(s.geo_lods[1].parent, Some(0));
    // level_changed reached the ROUTE.
    let Some(x3d_scene::runtime::AnimNode::Target(x3d_scene::runtime::Target::Switch(ids))) = s.anim_node("Level")
    else {
        panic!()
    };
    assert_eq!(s.switches[ids[0] as usize], 1);
}

#[test]
fn a_still_waits_for_every_level_it_needs() {
    let dir = folder("still");
    let mut s = x3d_scene::load(write_tree(&dir, Some(2000.0))).unwrap();
    // Low over the first child's middle: both levels refine.
    s.set_viewer(viewer(Vec3::new(-556.0, 300.0, 553.0)));
    s.advance_to(0.0);
    assert!(matches!(s.geo_lods[0].tiles, Tiles::Ready));
    assert!(matches!(s.geo_lods[1].tiles, Tiles::Ready));
    assert_eq!(s.draws.len(), 1 + 4 + 4);
    // Shown: three children, and the first child's four grandchildren in its place.
    assert_eq!(shown(&s), 3 + 4);
    // Flying away shows the root again (children stay loaded).
    s.set_viewer(viewer(Vec3::new(0.0, 50_000.0, 0.0)));
    s.advance_to(0.0);
    assert_eq!(shown(&s), 1);
}

#[test]
fn without_a_range_screen_space_error_decides_and_the_first_viewpoint_counts_at_load() {
    let dir = folder("sse");
    let path = write_tree(&dir, None);
    // 50 km up, a 2.2 km tile is a few pixels: the root is enough.
    let s = x3d_scene::load(&path).unwrap();
    assert!(matches!(s.geo_lods[0].tiles, Tiles::Idle));
    // From 3 km the tile's error (radius / 32 ≈ 49 m) is ~10 px on a 720-pixel window: refine.
    let mut s = x3d_scene::load(&path).unwrap();
    s.set_viewer(viewer(Vec3::new(0.0, 3000.0, 0.0)));
    s.advance_to(0.0);
    assert_eq!(s.geo_lods[0].level, 1);
    // A coarser tolerance keeps the root.
    let mut s = x3d_scene::load(&path).unwrap();
    s.geo_pixel_error = 50.0;
    s.set_viewer(viewer(Vec3::new(0.0, 3000.0, 0.0)));
    s.advance_to(0.0);
    assert_eq!(s.geo_lods[0].level, 0);
}

#[test]
fn the_sample_scene_streams_its_tiles_for_the_first_viewpoint_and_loses_nothing() {
    let s = x3d_scene::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes/40_geospatial.x3d")).unwrap();
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.geo_lods[0].level, 1, "the four tiles are in");
    assert_eq!(s.geo_lods.len(), 1);
    assert_eq!(s.viewpoints.len(), 2);
}
