//! X3D layers drawn: each over the ones before it, with its own camera, inside its Viewport; a
//! LayoutLayer's Layout in pixels.

use x3d_render::{Gpu, Shot, render_scene};

const SIZE: (u32, u32) = (160, 120);

fn gpu() -> Option<Gpu> {
    x3d_render::validation::install("warn");
    match Gpu::headless(x3d_render::Backend::Auto) {
        Ok(g) => Some(g),
        Err(e) if std::env::var_os("X3D_REQUIRE_GPU").is_some() => {
            panic!("X3D_REQUIRE_GPU is set but there is no adapter: {e}")
        }
        Err(e) => {
            eprintln!("SKIPPED (no adapter): {e}");
            None
        }
    }
}

/// The pixel `x`, `y` from the top left.
fn px(i: &image::RgbaImage, x: u32, y: u32) -> [u8; 3] {
    let p = i.get_pixel(x, y);
    [p[0], p[1], p[2]]
}

fn close(a: [u8; 3], b: [u8; 3]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= 3)
}

const RED: [u8; 3] = [255, 0, 0];
const GREEN: [u8; 3] = [0, 255, 0];
const BLUE: [u8; 3] = [0, 0, 255];

#[test]
fn later_layers_draw_over_earlier_ones_in_their_viewports() {
    let Some(gpu) = gpu() else { return };
    // Layer 0: a red wall right in front of the camera, nearer than anything in the other layers.
    // Layer 1: a blue wall seen by its own camera, in the lower left quarter of the window.
    // Layer 2: a LayoutLayer with a green 40 × 20 pixel bar pinned 8 pixels from the top right.
    let s = x3d_scene::parse_str(
        "<X3D><Scene>
           <NavigationInfo headlight='false'/>
           <Viewpoint position='0 0 1'/>
           <Shape><Appearance><UnlitMaterial emissiveColor='1 0 0'/></Appearance><Box size='50 50 0.1'/></Shape>
           <LayerSet order='0 1 2'>
             <Layer>
               <Viewport containerField='viewport' clipBoundary='0 0.5 0 0.5'/>
               <Viewpoint position='0 0 30'/>
               <Shape><Appearance><UnlitMaterial emissiveColor='0 0 1'/></Appearance><Box size='100 100 0.1'/></Shape>
             </Layer>
             <LayoutLayer>
               <Layout containerField='layout' align='\"RIGHT\" \"TOP\"' offset='-8 -8' offsetUnits='\"PIXEL\"'
                       size='40 20' sizeUnits='\"PIXEL\"' scaleMode='\"PIXEL\"'/>
               <Shape><Appearance><UnlitMaterial emissiveColor='0 1 0'/></Appearance><Rectangle2D size='40 20'/></Shape>
             </LayoutLayer>
           </LayerSet>
         </Scene></X3D>",
    )
    .unwrap();
    assert!(s.report.is_lossless(), "{}", s.report);
    let img = render_scene(&gpu, &s, &Shot { size: SIZE, msaa: 1, ..Default::default() }).unwrap();
    assert!(close(px(&img, 120, 30), RED), "layer 0 where no other layer draws: {:?}", px(&img, 120, 30));
    assert!(close(px(&img, 20, 100), BLUE), "layer 1 in its viewport: {:?}", px(&img, 20, 100));
    assert!(close(px(&img, 100, 100), RED), "…and not outside it: {:?}", px(&img, 100, 100));
    assert!(close(px(&img, 40, 59), RED) && close(px(&img, 40, 61), BLUE), "its top edge at half height");
    // The bar: x 112…152, y 8…28 from the top left.
    assert!(close(px(&img, 132, 18), GREEN), "the bar: {:?}", px(&img, 132, 18));
    assert!(close(px(&img, 113, 9), GREEN) && close(px(&img, 151, 27), GREEN), "its corners");
    assert!(close(px(&img, 110, 18), RED) && close(px(&img, 154, 18), RED), "and no wider");
    assert!(close(px(&img, 132, 6), RED) && close(px(&img, 132, 30), RED), "and no taller");
    x3d_render::validation::assert_clean("layers");
}

#[test]
fn a_layer_left_out_of_order_is_not_drawn() {
    let Some(gpu) = gpu() else { return };
    let s = x3d_scene::parse_str(
        "<X3D><Scene>
           <NavigationInfo headlight='false'/>
           <Viewpoint position='0 0 1'/>
           <Shape><Appearance><UnlitMaterial emissiveColor='1 0 0'/></Appearance><Box size='50 50 0.1'/></Shape>
           <LayerSet order='0'>
             <Layer><Shape><Appearance><UnlitMaterial emissiveColor='0 0 1'/></Appearance><Box size='100 100 0.1'/></Shape></Layer>
           </LayerSet>
         </Scene></X3D>",
    )
    .unwrap();
    let img = render_scene(&gpu, &s, &Shot { size: SIZE, msaa: 1, ..Default::default() }).unwrap();
    assert!(close(px(&img, 80, 60), RED), "{:?}", px(&img, 80, 60));
    x3d_render::validation::assert_clean("layer left out");
}

#[test]
fn a_layer_has_its_own_background_and_fog() {
    let Some(gpu) = gpu() else { return };
    // Layer 1 (left half): a blue Background and nothing else. Layer 2 (right half): a white wall
    // 50 m away in a green fog with a 10 m range, so it is all fog. Layer 0's red wall shows nowhere
    // except where neither layer draws (there is no such place), and its own fog stays off.
    let s = x3d_scene::parse_str(
        "<X3D><Scene>
           <NavigationInfo headlight='false'/>
           <Viewpoint position='0 0 1'/>
           <Shape><Appearance><UnlitMaterial emissiveColor='1 0 0'/></Appearance><Box size='50 50 0.1'/></Shape>
           <LayerSet order='0 1 2'>
             <Layer>
               <Viewport containerField='viewport' clipBoundary='0 0.5 0 1'/>
               <Viewpoint position='0 0 5'/>
               <Background skyColor='0 0 1'/>
             </Layer>
             <Layer>
               <Viewport containerField='viewport' clipBoundary='0.5 1 0 1'/>
               <Viewpoint position='0 0 50'/>
               <Fog color='0 1 0' visibilityRange='10'/>
               <Shape><Appearance><UnlitMaterial emissiveColor='1 1 1'/></Appearance><Box size='500 500 0.1'/></Shape>
             </Layer>
           </LayerSet>
         </Scene></X3D>",
    )
    .unwrap();
    assert!(s.report.is_lossless(), "{}", s.report);
    let img = render_scene(&gpu, &s, &Shot { size: SIZE, msaa: 1, ..Default::default() }).unwrap();
    assert!(close(px(&img, 40, 60), BLUE), "layer 1's Background: {:?}", px(&img, 40, 60));
    assert!(close(px(&img, 120, 60), GREEN), "layer 2's Fog: {:?}", px(&img, 120, 60));
    x3d_render::validation::assert_clean("layer background and fog");
}
