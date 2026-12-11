//! Volume rendering, GPU point clouds and particle emitters, checked by pixels.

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

/// A scene on a dark blue background, seen from `eye` on +Z, with `body` in it.
fn scene(eye: f32, body: &str) -> String {
    format!(
        "<X3D><Scene><Background skyColor='0 0 0.3'/><NavigationInfo headlight='true'/>
           <Viewpoint position='0 0 {eye}'/>{body}</Scene></X3D>"
    )
}

fn is_bg(p: [u8; 3]) -> bool {
    p[0] < 10 && p[1] < 10 && (60..95).contains(&p[2])
}

#[test]
fn a_volume_is_ray_marched_from_outside_and_inside() {
    let Some(gpu) = gpu() else { return };
    // Solid red voxels, fully opaque.
    let vol = "<VolumeData dimensions='2 2 2'><PixelTexture3D containerField='voxels'
                 image='4 2 1 1 0xFF0000FF 0xFF0000FF'/></VolumeData>";
    let img = render(&gpu, &scene(6.0, vol));
    let c = px(&img, 48, 48);
    assert!(c[0] > 200 && c[1] < 30 && c[2] < 30, "the middle is red: {c:?}");
    assert!(is_bg(px(&img, 2, 2)), "the corner is background: {:?}", px(&img, 2, 2));
    // From inside the box its back faces are drawn: still red all around.
    let img = render(&gpu, &scene(0.5, vol));
    let (c, k) = (px(&img, 48, 48), px(&img, 4, 4));
    assert!(c[0] > 200 && k[0] > 200, "inside, red everywhere: {c:?} {k:?}");
    x3d_render::validation::assert_clean("volume outside and inside");
}

#[test]
fn a_shape_in_front_hides_the_volume() {
    let Some(gpu) = gpu() else { return };
    let body = "<VolumeData dimensions='2 2 2'><PixelTexture3D containerField='voxels' image='4 1 1 1 0xFF0000FF'/></VolumeData>
       <Transform translation='0 0 2'><Shape><Appearance><UnlitMaterial emissiveColor='0 1 0'/></Appearance>
         <Box size='0.5 0.5 0.1'/></Shape></Transform>";
    let img = render(&gpu, &scene(6.0, body));
    let (c, side) = (px(&img, 48, 48), px(&img, 48, 30));
    assert!(c[1] > 200 && c[0] < 30, "the green card covers the middle: {c:?}");
    assert!(side[0] > 200 && side[1] < 30, "red around it: {side:?}");
    x3d_render::validation::assert_clean("volume depth test");
}

#[test]
fn projection_styles_take_the_max_min_and_average() {
    let Some(gpu) = gpu() else { return };
    // Grey voxels: 0x40 at the back, 0xFF at the front.
    let grey = |kind: &str| {
        let body = format!(
            "<VolumeData dimensions='2 2 2'><PixelTexture3D containerField='voxels' image='1 1 1 4 0x40 0x40 0xFF 0xFF'/>
               <ProjectionVolumeStyle type='{kind}'/></VolumeData>"
        );
        px(&render(&gpu, &scene(6.0, &body)), 48, 48)[0]
    };
    let (max, avg, min) = (grey("MAX"), grey("AVERAGE"), grey("MIN"));
    assert!(max > 240, "MAX is the brightest voxel: {max}");
    assert!((60..80).contains(&min), "MIN is the darkest: {min}");
    assert!(avg > min + 40 && avg < max - 40, "AVERAGE between: {min} {avg} {max}");
    x3d_render::validation::assert_clean("projection styles");
}

#[test]
fn a_disabled_segment_is_not_drawn() {
    let Some(gpu) = gpu() else { return };
    let seg = |enabled: &str| {
        let body = format!(
            "<SegmentedVolumeData dimensions='2 2 2' segmentEnabled='{enabled}'>
               <PixelTexture3D containerField='voxels' image='4 1 1 1 0x00FF00FF'/>
               <PixelTexture3D containerField='segmentIdentifiers' image='1 2 1 1 1 1'/>
               <OpacityMapVolumeStyle/><OpacityMapVolumeStyle/>
             </SegmentedVolumeData>"
        );
        px(&render(&gpu, &scene(6.0, &body)), 48, 48)
    };
    let on = seg("true true");
    assert!(on[1] > 200, "segment 1 drawn green: {on:?}");
    let off = seg("true false");
    assert!(is_bg(off), "segment 1 disabled: {off:?}");
    x3d_render::validation::assert_clean("segments");
}

#[test]
fn an_iso_surface_is_drawn_where_the_intensity_crosses_its_value() {
    let Some(gpu) = gpu() else { return };
    // Intensity rises towards the viewer: every ray crosses 0.5 once, in the middle of the box.
    let iso = |values: &str| {
        let body = format!(
            "<IsoSurfaceVolumeData dimensions='2 2 2' surfaceValues='{values}'>
               <PixelTexture3D containerField='voxels' image='1 1 1 2 0x00 0xFF'/></IsoSurfaceVolumeData>"
        );
        px(&render(&gpu, &scene(6.0, &body)), 48, 48)
    };
    let hit = iso("0.5");
    assert!((90..170).contains(&hit[0]) && hit[0] == hit[1], "a lit grey surface: {hit:?}");
    assert!(is_bg(iso("2")), "no crossing, no surface");
    x3d_render::validation::assert_clean("iso surface");
}

/// A PointSet of `n × n` points on a square of side `side` at z = 0, red, `size` px.
fn grid_cloud(n: usize, side: f32, size: f32) -> String {
    let mut pts = String::new();
    for i in 0..n {
        for j in 0..n {
            let (x, y) = ((i as f32 / (n - 1) as f32 - 0.5) * side, (j as f32 / (n - 1) as f32 - 0.5) * side);
            pts.push_str(&format!("{x:.4} {y:.4} 0 "));
        }
    }
    format!(
        "<Shape><Appearance><Material emissiveColor='1 0 0'/>
           <PointProperties pointSizeScaleFactor='{size}' pointSizeMinValue='{size}' pointSizeMaxValue='{size}'/></Appearance>
           <PointSet><Coordinate point='{pts}'/></PointSet></Shape>"
    )
}

fn red_share(i: &image::RgbaImage) -> f32 {
    i.pixels().filter(|p| p[0] > 150 && p[1] < 60).count() as f32 / (i.width() * i.height()) as f32
}

#[test]
fn a_large_point_set_is_drawn_by_the_gpu_cloud_and_hidden_by_shapes_in_front() {
    let Some(gpu) = gpu() else { return };
    const { assert!(130 * 130 >= x3d_render::points::MIN_POINTS) };
    let body = format!(
        "{}<Transform translation='0 0 1'><Shape><Appearance><UnlitMaterial emissiveColor='0 1 0'/></Appearance>
           <Box size='0.6 0.6 0.1'/></Shape></Transform>",
        grid_cloud(130, 4.0, 4.0)
    );
    let img = render(&gpu, &scene(6.0, &body));
    let (c, side) = (px(&img, 48, 48), px(&img, 48, 28));
    assert!(c[1] > 200 && c[0] < 30, "the green card in front: {c:?}");
    assert!(side[0] > 150 && side[1] < 60, "red points around it: {side:?}");
    assert!(is_bg(px(&img, 1, 1)), "background outside the square");
    x3d_render::validation::assert_clean("gpu point cloud");
}

#[test]
fn far_away_the_cloud_keeps_fewer_points_but_the_same_look() {
    let Some(gpu) = gpu() else { return };
    // 40 000 points 1 px each, seen from far: they crowd far under a pixel.
    let x3d = scene(40.0, &grid_cloud(200, 4.0, 1.0));
    let s = x3d_scene::parse_str(&x3d).unwrap();
    let shot = |lod: bool| {
        let settings = RenderSettings { point_lod: lod, ..Default::default() };
        render_scene(&gpu, &s, &Shot { size: SIZE, msaa: 1, settings, viewpoint: None }).unwrap()
    };
    let (all, thinned) = (red_share(&shot(false)), red_share(&shot(true)));
    assert!(all > 0.01, "the square shows: {all}");
    assert!((thinned / all - 1.0).abs() < 0.3, "the thinned cloud covers about as much: {all} vs {thinned}");
    x3d_render::validation::assert_clean("point lod");
}

#[test]
fn a_bounding_box_keeps_surface_emitted_particles_in() {
    let Some(gpu) = gpu() else { return };
    if !gpu.budget.gpu_cull {
        return; // no compute: no particles
    }
    let system = |bounded: bool| {
        let bounds = if bounded {
            "<BoundedPhysicsModel><Box containerField='geometry' size='1 1 1'/></BoundedPhysicsModel>"
        } else {
            ""
        };
        scene(
            6.0,
            &format!(
                "<ParticleSystem maxParticles='600' particleLifetime='3' particleSize='0.05 0.05'>
                   <SurfaceEmitter speed='3'><Sphere containerField='surface' radius='0.2'/></SurfaceEmitter>{bounds}
                   <Appearance><UnlitMaterial emissiveColor='1 1 1'/></Appearance></ParticleSystem>"
            ),
        )
    };
    // White pixels outside the box's picture (it spans about 30..66 at this distance), with a margin.
    let outside = |img: &image::RgbaImage| {
        img.enumerate_pixels().filter(|(x, y, p)| (*x < 24 || *x > 72 || *y < 24 || *y > 72) && p[0] > 100).count()
    };
    let free = render(&gpu, &system(false));
    let kept = render(&gpu, &system(true));
    assert!(outside(&free) > 20, "without bounds they fly out: {}", outside(&free));
    assert_eq!(outside(&kept), 0, "the box keeps them in");
    assert!(kept.pixels().filter(|p| p[0] > 100).count() > 50, "and they are there");
    x3d_render::validation::assert_clean("bounded particles");
}
