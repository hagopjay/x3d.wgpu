//! Live GeneratedCubeMapTexture, TextureProjector(Parallel) and weighted-blended OIT, checked by pixels.

use x3d_render::{Gpu, RenderSettings, Shot, render_scene};

const SIZE: (u32, u32) = (96, 96);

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

fn px(i: &image::RgbaImage, x: u32, y: u32) -> [u8; 3] {
    let p = i.get_pixel(x, y);
    [p[0], p[1], p[2]]
}

fn render(gpu: &Gpu, x3d: &str, msaa: u32, settings: RenderSettings) -> image::RgbaImage {
    let s = x3d_scene::parse_str(x3d).unwrap();
    render_scene(gpu, &s, &Shot { size: SIZE, msaa, settings, viewpoint: None }).unwrap()
}

/// An unlit wall: a thin box of colour `c` at `at`, `size` across.
fn wall(at: &str, size: &str, c: &str) -> String {
    format!(
        "<Transform translation='{at}'><Shape><Appearance><UnlitMaterial emissiveColor='{c}'/></Appearance>
           <Box size='{size}'/></Shape></Transform>"
    )
}

#[test]
fn a_generated_cube_map_reflects_the_shapes_around_it() {
    let Some(gpu) = gpu() else { return };
    // A mirror ball; red behind the camera, green to the right (+X), blue to the left (−X).
    let x3d = format!(
        "<X3D><Scene><NavigationInfo headlight='false'/><Viewpoint position='0 0 5'/>
           <Shape><Appearance><UnlitMaterial emissiveColor='1 1 1'/>
             <GeneratedCubeMapTexture update='ALWAYS' size='64'/></Appearance><Sphere radius='1'/></Shape>
           {}{}{}
         </Scene></X3D>",
        wall("0 0 9", "40 40 0.1", "1 0 0"),
        wall("6 0 0", "0.1 40 40", "0 1 0"),
        wall("-6 0 0", "0.1 40 40", "0 0 1"),
    );
    let img = render(&gpu, &x3d, 1, RenderSettings::default());
    // The middle of the ball looks straight back, at the red wall behind the camera.
    let centre = px(&img, 48, 48);
    assert!(centre[0] > 200 && centre[1] < 40 && centre[2] < 40, "centre reflects red: {centre:?}");
    // At 45° on its right the ball turns the view ray to +X: green. On its left, −X: blue.
    // (A face drawn the wrong way round would swap these.)
    let (right, left) = (px(&img, 66, 48), px(&img, 30, 48));
    assert!(right[1] > 150 && right[0] < 60 && right[2] < 60, "right side reflects green: {right:?}");
    assert!(left[2] > 150 && left[0] < 60 && left[1] < 60, "left side reflects blue: {left:?}");
    x3d_render::validation::assert_clean("generated cube map");
}

#[test]
fn a_texture_projector_tints_what_it_reaches_and_shadows_stop_it() {
    let Some(gpu) = gpu() else { return };
    // A white wall at z = 0, a green slide projected from z = 5, a thin card in the beam at z = 3.
    // The card's shadow on the wall reaches x = 1.25; the camera sees the wall from x = 0.71 out.
    let scene = |shadows: bool| {
        format!(
            "<X3D><Scene><NavigationInfo headlight='false'/><Viewpoint position='0 0 10'/>
               {}{}
               <TextureProjector location='0 0 5' direction='0 0 -1' fieldOfView='0.6' shadows='{shadows}'>
                 <PixelTexture image='1 1 3 0x00FF00'/>
               </TextureProjector>
             </Scene></X3D>",
            wall("0 0 0", "20 20 0.1", "1 1 1"),
            wall("0 0 3", "1 1 0.05", "1 1 1"),
        )
    };
    let shadowed = RenderSettings { shadows: true, ..Default::default() };
    let free = render(&gpu, &scene(false), 1, shadowed);
    let blocked = render(&gpu, &scene(true), 1, shadowed);
    // Far outside the beam the wall stays white.
    assert!(px(&free, 4, 4).iter().all(|&c| c > 240), "outside the beam: {:?}", px(&free, 4, 4));
    // The wall just beside the box, inside the beam, where the box is in the projector's way.
    let (beside, wide) = ((58, 48), (64, 48)); // x = 0.86 (in the shadow) and x = 1.38 (past it)
    let p = px(&free, beside.0, beside.1);
    assert!(p[1] > 200 && p[0] < 40 && p[2] < 40, "without shadows the picture passes the box: {p:?}");
    let p = px(&blocked, beside.0, beside.1);
    assert!(p.iter().all(|&c| c > 240), "with shadows the box stops it: {p:?}");
    let p = px(&blocked, wide.0, wide.1);
    assert!(p[1] > 200 && p[0] < 40, "past the box's shadow the picture lands: {p:?}");
    x3d_render::validation::assert_clean("texture projector");
}

#[test]
fn a_parallel_projector_keeps_its_rectangle_whatever_the_distance() {
    let Some(gpu) = gpu() else { return };
    let x3d = format!(
        "<X3D><Scene><NavigationInfo headlight='false'/><Viewpoint position='0 0 10'/>
           {}
           <TextureProjectorParallel location='0 0 50' direction='0 0 -1' fieldOfView='-1 -1 1 1'>
             <PixelTexture image='1 1 3 0xFF00FF'/>
           </TextureProjectorParallel>
         </Scene></X3D>",
        wall("0 0 0", "20 20 0.1", "1 1 1"),
    );
    let img = render(&gpu, &x3d, 1, RenderSettings::default());
    // The 2 × 2 square at the wall spans about 23 px around the centre (45° field of view at 10 units).
    let inside = px(&img, 48 + 9, 48 - 9);
    let outside = px(&img, 48 + 16, 48);
    assert!(inside[0] > 200 && inside[1] < 40 && inside[2] > 200, "inside the rectangle: {inside:?}");
    assert!(outside.iter().all(|&c| c > 240), "outside it: {outside:?}");
    x3d_render::validation::assert_clean("parallel projector");
}

/// Two unlit transparent panels, in either document order.
fn panels(red_first: bool) -> String {
    let red = "<Transform translation='0.3 0 0' rotation='0 1 0 0.5'><Shape><Appearance>
        <UnlitMaterial emissiveColor='1 0 0' transparency='0.5'/></Appearance><Box size='2 2 0.02'/></Shape></Transform>";
    let blue = "<Transform translation='-0.3 0 0' rotation='0 1 0 -0.5'><Shape><Appearance>
        <UnlitMaterial emissiveColor='0 0 1' transparency='0.5'/></Appearance><Box size='2 2 0.02'/></Shape></Transform>";
    let (a, b) = if red_first { (red, blue) } else { (blue, red) };
    format!("<X3D><Scene><NavigationInfo headlight='false'/><Viewpoint position='0 0 6'/>{a}{b}</Scene></X3D>")
}

#[test]
fn oit_blends_crossing_panels_the_same_in_any_order() {
    let Some(gpu) = gpu() else { return };
    let oit = RenderSettings { oit: true, ..Default::default() };
    for msaa in [1, 4] {
        let a = render(&gpu, &panels(true), msaa, oit);
        let b = render(&gpu, &panels(false), msaa, oit);
        let worst = a.pixels().zip(b.pixels()).flat_map(|(p, q)| (0..3).map(move |k| p[k].abs_diff(q[k]))).max();
        assert!(worst <= Some(1), "msaa {msaa}: the order of the panels changes the picture by {worst:?}");
        // Where they overlap both colours show.
        let mid = px(&a, 48, 48);
        assert!(mid[0] > 60 && mid[2] > 60 && mid[1] < 20, "msaa {msaa}: red and blue both show: {mid:?}");
    }
    x3d_render::validation::assert_clean("OIT order");
}

#[test]
fn oit_matches_sorted_blending_for_one_layer() {
    let Some(gpu) = gpu() else { return };
    let x3d = format!(
        "<X3D><Scene><NavigationInfo headlight='false'/><Viewpoint position='0 0 6'/>{}
           <Shape><Appearance><UnlitMaterial emissiveColor='0.2 0.6 1' transparency='0.4'/></Appearance>
             <Box size='1.5 1.5 0.02'/></Shape></Scene></X3D>",
        wall("0 0 -2", "20 20 0.1", "1 0.8 0.2"),
    );
    let sorted = render(&gpu, &x3d, 4, RenderSettings::default());
    let oit = render(&gpu, &x3d, 4, RenderSettings { oit: true, ..Default::default() });
    let worst = sorted.pixels().zip(oit.pixels()).flat_map(|(p, q)| (0..3).map(move |k| p[k].abs_diff(q[k]))).max();
    assert!(worst <= Some(2), "one transparent layer: OIT and sorting differ by {worst:?}");
    x3d_render::validation::assert_clean("OIT one layer");
}
