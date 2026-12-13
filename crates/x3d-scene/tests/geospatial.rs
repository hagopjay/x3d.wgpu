//! Geospatial nodes: frames, placement and the conversions behind them.

use glam::Vec3;

fn scene(body: &str) -> x3d_scene::Scene {
    x3d_scene::parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

fn centre(s: &x3d_scene::Scene, i: usize) -> Vec3 {
    s.draws[i].world_bounds().center()
}

#[test]
fn a_scene_without_geo_origin_is_drawn_around_its_first_place_with_up_as_y() {
    let s = scene(
        "<GeoLocation geoCoords='46.5 7.5 0'><Shape><Box size='10 10 10'/></Shape></GeoLocation>
         <GeoLocation geoCoords='46.5 7.5 1000'><Shape><Box size='10 10 10'/></Shape></GeoLocation>
         <GeoLocation geoCoords='46.51 7.5 0'><Shape><Box size='10 10 10'/></Shape></GeoLocation>",
    );
    assert!(centre(&s, 0).length() < 1e-3, "{}", centre(&s, 0));
    assert!((centre(&s, 1) - Vec3::new(0.0, 1000.0, 0.0)).length() < 0.01, "{}", centre(&s, 1));
    // 0.01° of latitude north is about 1112 m along −Z (the Earth curves it down by ~0.1 m).
    let n = centre(&s, 2);
    assert!((n.z + 1112.0).abs() < 2.0 && n.x.abs() < 0.01 && n.y.abs() < 0.2, "{n}");
    assert!(!s.report.approximated.is_empty());
}

#[test]
fn geo_origin_places_coordinates_relative_to_it() {
    let s = scene(
        "<GeoOrigin DEF='O' geoCoords='0 0 0' geoSystem='\"GD\"'/>
         <GeoLocation geoCoords='0 0 100'><GeoOrigin USE='O'/><Shape><Box/></Shape></GeoLocation>",
    );
    // Without rotateYUp the frame keeps geocentric axes: up at (0°, 0°) is +X.
    assert!((centre(&s, 0) - Vec3::new(100.0, 0.0, 0.0)).length() < 1e-3, "{}", centre(&s, 0));
    let s = scene(
        "<GeoOrigin geoCoords='0 0 0' rotateYUp='true'/>
         <GeoLocation geoCoords='0 0 100'><Shape><Box/></Shape></GeoLocation>",
    );
    assert!((centre(&s, 0) - Vec3::new(0.0, 100.0, 0.0)).length() < 1e-3, "{}", centre(&s, 0));
}

#[test]
fn utm_and_geocentric_name_the_same_places() {
    let s = scene(
        "<GeoOrigin geoCoords='37.7749 -122.4194 0' rotateYUp='true'/>
         <GeoLocation geoSystem='\"UTM\" \"Z10\"' geoCoords='4180999.4 551130.8 0'><Shape><Box/></Shape></GeoLocation>
         <GeoLocation geoSystem='\"GC\"' geoCoords='-2706174.847 -4261059.489 3885725.490'><Shape><Box/></Shape></GeoLocation>",
    );
    assert!(centre(&s, 0).length() < 2.0, "UTM: {}", centre(&s, 0));
    assert!(centre(&s, 1).length() < 0.01, "GC: {}", centre(&s, 1));
}

#[test]
fn geo_transform_turns_about_its_center_in_the_local_frame() {
    let s = scene(
        "<GeoOrigin geoCoords='10 20 0' rotateYUp='true'/>
         <GeoTransform DEF='T' geoCenter='10 20 0' translation='0 0 -5' rotation='0 1 0 1.5707963'>
           <Shape><Box size='1 1 1'/></Shape>
           <Transform translation='0 0 -10'><Shape><Box size='1 1 1'/></Shape></Transform>
         </GeoTransform>",
    );
    assert!((centre(&s, 0) - Vec3::new(0.0, 0.0, -5.0)).length() < 1e-3, "{}", centre(&s, 0));
    // −Z turned 90° about +Y points along −X.
    assert!((centre(&s, 1) - Vec3::new(-10.0, 0.0, -5.0)).length() < 1e-3, "{}", centre(&s, 1));
}

#[test]
fn geo_elevation_grid_faces_up_and_follows_its_heights() {
    let s = scene(
        "<GeoOrigin geoCoords='0 0 0' rotateYUp='true'/>
         <Shape><GeoElevationGrid xDimension='3' zDimension='3' xSpacing='0.001' zSpacing='0.001' yScale='2'
            height='0 0 0 0 50 0 0 0 0'/></Shape>",
    );
    let m = &s.draws[0].mesh;
    let top = m.vertices.iter().map(|v| v.position[1]).fold(f32::MIN, f32::max);
    assert!((top - 100.0).abs() < 0.1, "yScale doubles the peak: {top}");
    let b = s.draws[0].world_bounds();
    // 0.002° of longitude at the equator is about 222.6 m east; of latitude, about 221.1 m north (−Z).
    assert!((b.max.x - 222.6).abs() < 0.5 && (b.min.z + 221.1).abs() < 0.5, "{b:?}");
    let up = m.vertices.iter().filter(|v| v.normal[1] > 0.5).count();
    assert_eq!(up, m.vertices.len(), "every normal faces up");
}

#[test]
fn geo_coordinate_feeds_ordinary_geometry_and_geo_viewpoint_looks_from_its_place() {
    let s = scene(
        "<GeoViewpoint position='46.5 7.5 3000' description='above'/>
         <Shape><IndexedLineSet coordIndex='0 1 -1'><GeoCoordinate point='46.5 7.5 0 46.5 7.52 0'/></IndexedLineSet></Shape>",
    );
    let vp = &s.viewpoints[0];
    // The frame is centred on the line's first point; the viewpoint stands 3000 m above it, looking north.
    assert!((vp.position - Vec3::new(0.0, 3000.0, 0.0)).length() < 0.5, "{}", vp.position);
    assert!((vp.forward() - Vec3::NEG_Z).length() < 1e-3, "{}", vp.forward());
    let b = s.draws[0].world_bounds();
    assert!(b.max.x > 1500.0, "0.02° of longitude at 46.5° N is about 1530 m: {b:?}");
    // Speed from elevation: 3000 / 10.
    assert!((s.navigation.speed - 300.0).abs() < 1.0, "{}", s.navigation.speed);
}

fn anim_id(s: &x3d_scene::Scene, def: &str) -> u32 {
    s.animation.names.iter().position(|n| n == def).unwrap() as u32
}

#[test]
fn geo_position_interpolator_moves_a_geo_location_along_geographic_keys() {
    let mut s = scene(
        "<GeoOrigin geoCoords='0 0 0' rotateYUp='true'/>
         <GeoLocation DEF='Plane' geoCoords='0 0 0'><Shape><Box/></Shape></GeoLocation>
         <TimeSensor DEF='Clock' cycleInterval='10' loop='true'/>
         <GeoPositionInterpolator DEF='Path' key='0 1' keyValue='0 0 1000 0.01 0 1000'/>
         <Transform DEF='Shadow'><Shape><Box/></Shape></Transform>
         <ROUTE fromNode='Clock' fromField='fraction_changed' toNode='Path' toField='set_fraction'/>
         <ROUTE fromNode='Path' fromField='geovalue_changed' toNode='Plane' toField='set_geoCoords'/>
         <ROUTE fromNode='Path' fromField='value_changed' toNode='Shadow' toField='set_translation'/>",
    );
    let changes = s.advance(5.0);
    assert!(changes.transforms);
    let plane = centre(&s, 0);
    let shadow = centre(&s, 1);
    // Half way: 0.005° north (about 553 m along −Z), 1000 m up.
    assert!((plane - Vec3::new(0.0, 1000.0, -552.8)).length() < 2.0, "{plane}");
    assert!((plane - shadow).length() < 0.01, "both routes agree: {plane} {shadow}");
    let geo = s.read_field(&s.animation.nodes, anim_id(&s, "Plane"), "geoCoords");
    let Some(x3d_scene::access::Field::Value(x3d_scene::runtime::Value::Vec3d(c))) = geo else { panic!("{geo:?}") };
    assert!((c.x - 0.005).abs() < 1e-9 && c.y.abs() < 1e-9 && (c.z - 1000.0).abs() < 1e-6, "f64 all the way: {c}");
}

#[test]
fn geo_proximity_sensor_reports_where_the_viewer_is_on_the_earth() {
    let mut s = scene(
        "<GeoOrigin geoCoords='51.5 0 0' rotateYUp='true'/>
         <GeoProximitySensor DEF='Near' geoCenter='51.5 0 0' size='1000 1000 1000'/>
         <Transform DEF='Seen'/>
         <ROUTE fromNode='Near' fromField='position_changed' toNode='Seen' toField='set_translation'/>",
    );
    let view = glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 100.0, 0.0), Vec3::new(0.0, 100.0, -1.0), Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective(0.8, 1.0, 0.1, 100.0);
    s.set_viewer(x3d_scene::envsense::Viewer {
        position: Vec3::new(0.0, 100.0, 0.0),
        orientation: glam::Quat::IDENTITY,
        view_proj: proj * view,
    });
    let out = s.inject("", "", x3d_scene::runtime::Value::Bool(true), 1.0);
    let geo = out.iter().find(|(d, f, _)| d == "Near" && f == "geoCoord").map(|e| e.2);
    let Some(x3d_scene::runtime::Value::Vec3d(c)) = geo else { panic!("{out:?}") };
    assert!((c.x - 51.5).abs() < 1e-9 && c.y.abs() < 1e-9 && (c.z - 100.0).abs() < 1e-3, "{c}");
}

#[test]
fn geo_touch_sensor_reports_the_hit_in_geographic_coordinates() {
    let mut s = scene(
        "<GeoOrigin geoCoords='-33.86 151.21 0' rotateYUp='true'/>
         <Group><GeoTouchSensor DEF='Touch'/><Shape><Box size='10 10 10'/></Shape></Group>",
    );
    let p = s.pointer(Vec3::new(0.0, 50.0, 0.0), Vec3::NEG_Y, x3d_scene::pointer::PointerKind::Move, 1.0);
    let id = anim_id(&s, "Touch");
    let hit = p.events.iter().find(|e| e.0 == id && e.1 == "hitGeoCoord").map(|e| e.2);
    let Some(x3d_scene::runtime::Value::Vec3d(c)) = hit else { panic!("{:?}", p.events) };
    assert!((c.x + 33.86).abs() < 1e-7 && (c.y - 151.21).abs() < 1e-7 && (c.z - 5.0).abs() < 1e-3, "{c}");
}
