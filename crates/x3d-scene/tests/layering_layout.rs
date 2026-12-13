//! X3D Layering (LayerSet, Layer, Viewport), Layout (LayoutLayer, LayoutGroup, Layout) and ScreenFontStyle.

use glam::{Mat4, Quat, Vec3};
use x3d_scene::envsense::Viewer;
use x3d_scene::layering::{LayerCamera, PIXELS_PER_POINT};

fn scene(body: &str) -> x3d_scene::Scene {
    x3d_scene::parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

fn viewer_at(position: Vec3, aspect: f32) -> Viewer {
    let view = Mat4::from_translation(position).inverse();
    let proj = glam::camera::rh::proj::directx::perspective(0.8, aspect, 0.1, 100.0);
    Viewer { position, orientation: Quat::IDENTITY, view_proj: proj * view }
}

#[test]
fn a_layer_set_numbers_its_layers_and_keeps_their_cameras() {
    let s = scene(
        "<Viewpoint position='0 0 5'/>
         <Shape><Box/></Shape>
         <LayerSet order='0 2'>
           <Layer DEF='A'>
             <Viewport containerField='viewport' clipBoundary='0.5 1 0 0.5'/>
             <Viewpoint position='0 3 0' fieldOfView='0.5'/>
             <PointLight/>
             <Shape><Sphere/></Shape>
           </Layer>
           <LayoutLayer DEF='B'><Shape><Box/></Shape></LayoutLayer>
         </LayerSet>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.layers.len(), 3);
    assert_eq!(s.layers[1].def, "A");
    assert_eq!(s.layers[1].clip, [0.5, 1.0, 0.0, 0.5]);
    assert!(
        matches!(s.layers[1].camera, LayerCamera::Perspective { position, .. } if position == Vec3::new(0.0, 3.0, 0.0))
    );
    assert_eq!(s.layers[2].camera, LayerCamera::LAYOUT);
    assert_eq!(s.draws.iter().map(|d| d.layer).collect::<Vec<_>>(), [0, 1, 2]);
    assert_eq!(s.lights[0].layer, 1, "a layer's light lights only that layer");
    assert_eq!(s.viewpoints.len(), 1, "a layer's camera is not one of the viewer's viewpoints");
    // `order` leaves layer 1 out.
    assert_eq!(s.drawn_layers(), [0, 2]);
    assert!(!s.layer_drawn(1));
    // Layer 0's bounds are the viewer's: the other layers' shapes don't count.
    assert_eq!(s.bounds().size(), Vec3::splat(2.0));
}

#[test]
fn without_a_layer_set_there_is_only_layer_0() {
    let s = scene("<Shape><Box/></Shape>");
    assert!(s.layers.is_empty());
    assert_eq!(s.drawn_layers(), [0]);
    assert!(!s.has_layouts());
}

#[test]
fn a_layer_camera_sees_into_its_viewport() {
    let s = scene(
        "<LayerSet order='1'><Layer>
           <Viewport containerField='viewport' clipBoundary='0 0.5 0 1'/>
           <OrthoViewpoint position='0 0 5' fieldOfView='-2 -1 2 1'/>
         </Layer></LayerSet>",
    );
    let l = &s.layers[1];
    // A 2:1 window, half of it: a 1:1 viewport, so the 4 × 2 box grows to 4 × 4.
    assert!((l.aspect(2.0) - 1.0).abs() < 1e-6);
    let (view, proj) = l.view_projection(2.0).unwrap();
    let m = l.to_window() * proj * view;
    // The box's right edge lands on the viewport's right edge, the window's middle.
    let edge = m.project_point3(Vec3::new(2.0, 0.0, 0.0));
    assert!((edge.x - 0.0).abs() < 1e-5 && edge.y.abs() < 1e-5, "{edge}");
    let top = m.project_point3(Vec3::new(0.0, 2.0, 0.0));
    assert!((top.y - 1.0).abs() < 1e-5 && (top.x + 0.5).abs() < 1e-5, "{top}");
}

/// Where the draw's local point `p` lands, in pixels from the window's bottom left, seen through the
/// LayoutLayer's camera in an 800 × 600 window.
fn pixel_of(s: &x3d_scene::Scene, draw: usize, p: Vec3, size: (u32, u32)) -> glam::Vec2 {
    let l = &s.layers[s.draws[draw].layer as usize];
    let aspect = size.0 as f32 / size.1 as f32;
    let (view, proj) = l.view_projection(aspect).unwrap();
    let ndc = (l.to_window() * proj * view).project_point3(s.draws[draw].transform.transform_point3(p));
    glam::Vec2::new((ndc.x + 1.0) * 0.5 * size.0 as f32, (ndc.y + 1.0) * 0.5 * size.1 as f32)
}

#[test]
fn a_layout_pins_a_panel_in_pixels_to_a_corner() {
    let mut s = scene(
        "<LayerSet order='1'><LayoutLayer>
           <LayoutGroup>
             <Layout containerField='layout' align='\"LEFT\" \"TOP\"' offset='10 -20' offsetUnits='\"PIXEL\"'
                     size='100 50' sizeUnits='\"PIXEL\"' scaleMode='\"PIXEL\"'/>
             <Shape><Rectangle2D size='100 50'/></Shape>
           </LayoutGroup>
         </LayoutLayer></LayerSet>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    assert!(s.has_layouts());
    s.set_viewport(800, 600);
    // The rectangle's corners, in pixels: 10 from the left, 20 below the top, 100 × 50.
    let lo = pixel_of(&s, 0, Vec3::new(-50.0, -25.0, 0.0), (800, 600));
    let hi = pixel_of(&s, 0, Vec3::new(50.0, 25.0, 0.0), (800, 600));
    assert!(lo.abs_diff_eq(glam::Vec2::new(10.0, 530.0), 1e-2), "{lo}");
    assert!(hi.abs_diff_eq(glam::Vec2::new(110.0, 580.0), 1e-2), "{hi}");
    // A wider window: still pinned, still the same size in pixels.
    assert!(s.set_viewport(1600, 600), "the layout moved");
    let lo = pixel_of(&s, 0, Vec3::new(-50.0, -25.0, 0.0), (1600, 600));
    let hi = pixel_of(&s, 0, Vec3::new(50.0, 25.0, 0.0), (1600, 600));
    assert!(lo.abs_diff_eq(glam::Vec2::new(10.0, 530.0), 1e-2), "{lo}");
    assert!(hi.abs_diff_eq(glam::Vec2::new(110.0, 580.0), 1e-2), "{hi}");
    assert!(!s.set_viewport(1600, 600), "same window, nothing moves");
}

#[test]
fn a_layout_takes_a_fraction_of_its_parent() {
    let mut s = scene(
        "<LayerSet order='1'><LayoutLayer>
           <Layout containerField='layout' align='\"RIGHT\" \"BOTTOM\"' size='0.5 0.25' scaleMode='\"FRACTION\"'/>
           <LayoutGroup>
             <Layout containerField='layout' size='0.5' scaleMode='\"FRACTION\"'/>
             <Shape><Rectangle2D size='1 1'/></Shape>
           </LayoutGroup>
         </LayoutLayer></LayerSet>",
    );
    s.set_viewport(800, 600);
    // The layer's layout: the bottom right quarter-height half: x 400…800, y 0…150. Its group: half
    // of that, centred: x 500…700, y 37.5…112.5.
    let lo = pixel_of(&s, 0, Vec3::new(-0.5, -0.5, 0.0), (800, 600));
    let hi = pixel_of(&s, 0, Vec3::new(0.5, 0.5, 0.0), (800, 600));
    assert!(lo.abs_diff_eq(glam::Vec2::new(500.0, 37.5), 1e-2), "{lo}");
    assert!(hi.abs_diff_eq(glam::Vec2::new(700.0, 112.5), 1e-2), "{hi}");
}

#[test]
fn screen_text_keeps_its_point_size_at_any_distance() {
    let mut s = scene(
        "<Transform translation='0 0 -4'><Shape>
           <Text string='\"hi\"'><ScreenFontStyle pointSize='18'/></Text>
         </Shape></Transform>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    for distance in [2.0, 9.0] {
        let viewer = viewer_at(Vec3::new(0.0, 0.0, distance), 800.0 / 600.0);
        s.set_view(viewer, 800, 600);
        let m = s.draws[0].transform;
        let a = viewer.view_proj.project_point3(m.transform_point3(Vec3::ZERO));
        let b = viewer.view_proj.project_point3(m.transform_point3(Vec3::Y));
        // One text unit (the font size) is 18 points = 24 pixels tall.
        let pixels = (b.y - a.y) * 0.5 * 600.0;
        assert!((pixels - 18.0 * PIXELS_PER_POINT).abs() < 0.05, "{pixels} at {distance}");
    }
}

#[test]
fn layers_outside_a_layer_set_are_reported() {
    let s = scene("<Layer><Shape><Box/></Shape></Layer>");
    assert_eq!(s.draws[0].layer, 0);
    assert!(s.report.to_string().contains("Layer outside a LayerSet"), "{}", s.report);
}

#[test]
fn an_ortho_viewpoint_keeps_its_box() {
    let s = scene("<OrthoViewpoint position='0 0 5' fieldOfView='-3 -2 3 2'/><Shape><Box/></Shape>");
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.viewpoints[0].ortho, Some([-3.0, -2.0, 3.0, 2.0]));
    assert_eq!(s.viewpoints[0].field_of_view, std::f32::consts::FRAC_PI_4);
}
