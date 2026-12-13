//! X3D 4.1 nodes closed late: RenderedTexture, LocalFog and FogCoordinate, checked by pixels.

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

fn render(gpu: &Gpu, x3d: &str) -> image::RgbaImage {
    let s = x3d_scene::parse_str(x3d).unwrap();
    render_scene(gpu, &s, &Shot { size: SIZE, msaa: 1, settings: RenderSettings::default(), viewpoint: None }).unwrap()
}

/// An unlit box of colour `c` at `at`, `size` across, named `def`.
fn wall(def: &str, at: &str, size: &str, c: &str) -> String {
    format!(
        "<Transform DEF='{def}' translation='{at}'><Shape><Appearance><UnlitMaterial emissiveColor='{c}'/></Appearance>
           <Box size='{size}'/></Shape></Transform>"
    )
}

/// A screen at the origin showing what a camera at z = −10, looking +Z, sees: red above, blue below,
/// green on its right (world −X), and a yellow card in its upper left, left out when `exclude`.
fn screen_scene(exclude: bool) -> String {
    let excluded = if exclude { "<Transform USE='Card' containerField='excludeNodes'/>" } else { "" };
    format!(
        "<X3D><Scene><NavigationInfo headlight='false'/><Viewpoint position='0 0 3.5'/>
           <Viewpoint DEF='Cam' position='0 0 -10' orientation='0 1 0 3.14159265'/>
           {}{}{}{}
           <Shape><Appearance><UnlitMaterial/>
             <RenderedTexture update='ALWAYS' dimensions='64 64 4 1 1'>
               <Viewpoint USE='Cam' containerField='viewpoint'/>{excluded}
             </RenderedTexture></Appearance><Box size='2 2 0.1'/></Shape>
         </Scene></X3D>",
        wall("Red", "0 10 20", "60 20 0.1", "1 0 0"),
        wall("Blue", "0 -10 20", "60 20 0.1", "0 0 1"),
        wall("Green", "-15 0 19.5", "30 40 0.1", "0 1 0"),
        wall("Card", "1 1 -5", "1.6 1.6 0.05", "1 1 0"),
    )
}

#[test]
fn a_rendered_texture_shows_its_viewpoint_the_right_way_up() {
    let Some(gpu) = gpu() else { return };
    let img = render(&gpu, &screen_scene(true));
    let (top_left, bottom_left, right) = (px(&img, 31, 31), px(&img, 31, 65), px(&img, 65, 48));
    assert!(top_left[0] > 200 && top_left[1] < 40 && top_left[2] < 40, "upper left is red: {top_left:?}");
    assert!(bottom_left[2] > 200 && bottom_left[0] < 40 && bottom_left[1] < 40, "lower left is blue: {bottom_left:?}");
    assert!(right[1] > 200 && right[0] < 40 && right[2] < 40, "the camera's right is green: {right:?}");
    // Around the screen: the black Background, not the walls (the main camera faces away from them).
    assert_eq!(px(&img, 4, 4), [0, 0, 0]);
    x3d_render::validation::assert_clean("rendered texture");
}

#[test]
fn a_rendered_texture_leaves_out_its_exclude_nodes() {
    let Some(gpu) = gpu() else { return };
    let with_card = render(&gpu, &screen_scene(false));
    let p = px(&with_card, 31, 31);
    assert!(p[0] > 200 && p[1] > 200 && p[2] < 40, "the card shows when not excluded: {p:?}");
    let without = render(&gpu, &screen_scene(true));
    let p = px(&without, 31, 31);
    assert!(p[0] > 200 && p[1] < 40, "an excluded card is left out: {p:?}");
    x3d_render::validation::assert_clean("rendered texture excludeNodes");
}

#[test]
fn an_ortho_rendered_texture_sees_a_box_of_the_world() {
    let Some(gpu) = gpu() else { return };
    // Straight down onto a ±2 box, far below the main camera's view: red at x 1…2, blue at x −2…−1.
    let x3d = format!(
        "<X3D><Scene><NavigationInfo headlight='false'/><Viewpoint position='0 0 3.5'/>
           {}{}
           <Shape><Appearance><UnlitMaterial/>
             <RenderedTexture dimensions='32 32 4 1 1'>
               <OrthoViewpoint containerField='viewpoint' position='0 -40 0' orientation='1 0 0 -1.5708'
                               fieldOfView='-2 -2 2 2'/>
             </RenderedTexture></Appearance><Box size='2 2 0.1'/></Shape>
         </Scene></X3D>",
        wall("Right", "1.5 -50 0", "1 0.1 4", "1 0 0"),
        wall("Left", "-1.5 -50 0", "1 0.1 4", "0 0 1"),
    );
    let img = render(&gpu, &x3d);
    let (right, left, middle) = (px(&img, 73, 48), px(&img, 23, 48), px(&img, 48, 48));
    assert!(right[0] > 200 && right[2] < 40, "right is red: {right:?}");
    assert!(left[2] > 200 && left[0] < 40, "left is blue: {left:?}");
    assert_eq!(middle, [0, 0, 0], "nothing between them but the Background");
    x3d_render::validation::assert_clean("ortho rendered texture");
}

#[test]
fn a_local_fog_fogs_only_its_own_group_in_place_of_the_fog() {
    let Some(gpu) = gpu() else { return };
    // Two white cards 5 m away under a blue Fog; the right one sits in a Group with a red LocalFog.
    // LINEAR over 10 m at 5 m: half way to the fog colour.
    let x3d = "<X3D><Scene><NavigationInfo headlight='false'/><Viewpoint position='0 0 5'/>
         <Fog color='0 0 1' visibilityRange='10'/>
         <Transform translation='-1 0 0'><Shape><Appearance><UnlitMaterial/></Appearance>
           <Box size='1.5 1.5 0.01'/></Shape></Transform>
         <Group>
           <LocalFog color='1 0 0' visibilityRange='10'/>
           <Transform translation='1 0 0'><Shape><Appearance><UnlitMaterial/></Appearance>
             <Box size='1.5 1.5 0.01'/></Shape></Transform>
         </Group>
         <Group>
           <LocalFog color='0 1 0' visibilityRange='10' enabled='false'/>
           <Transform translation='0 -1.6 0'><Shape><Appearance><UnlitMaterial/></Appearance>
             <Box size='1.5 1 0.01'/></Shape></Transform>
         </Group>
       </Scene></X3D>";
    let img = render(&gpu, x3d);
    let (left, right, below) = (px(&img, 25, 40), px(&img, 71, 40), px(&img, 48, 85));
    let near = |a: u8, b: u8| a.abs_diff(b) <= 12;
    assert!(near(left[0], 128) && near(left[1], 128) && left[2] > 240, "the Fog tints the left card blue: {left:?}");
    assert!(right[0] > 240 && near(right[1], 128) && near(right[2], 128), "the LocalFog tints its card red: {right:?}");
    assert!(near(below[0], 128) && below[2] > 240, "a disabled LocalFog leaves the Fog: {below:?}");
    x3d_render::validation::assert_clean("local fog");
}

#[test]
fn fog_coordinates_replace_the_distance() {
    let Some(gpu) = gpu() else { return };
    // A white quad whose left edge has fog depth 0 and right edge 1, under a black Fog too far away to show.
    let x3d = "<X3D><Scene><NavigationInfo headlight='false'/><Viewpoint position='0 0 5'/>
         <Fog color='0 0 0' visibilityRange='10000'/>
         <Shape><Appearance><UnlitMaterial/></Appearance>
           <IndexedFaceSet coordIndex='0 1 2 3 -1' solid='false'>
             <Coordinate point='-2 -1 0 2 -1 0 2 1 0 -2 1 0'/>
             <FogCoordinate depth='0 1 1 0'/>
           </IndexedFaceSet></Shape>
       </Scene></X3D>";
    let s = x3d_scene::parse_str(x3d).unwrap();
    assert!(s.draws[0].mesh.fog_coords);
    let img = render(&gpu, x3d);
    let (left, middle, right) = (px(&img, 6, 48)[0], px(&img, 48, 48)[0], px(&img, 89, 48)[0]);
    assert!(left > 230, "depth 0 is clear: {left}");
    assert!((110..=145).contains(&middle), "half way is half fogged: {middle}");
    assert!(right < 25, "depth 1 is all fog: {right}");
    x3d_render::validation::assert_clean("fog coordinates");
}
