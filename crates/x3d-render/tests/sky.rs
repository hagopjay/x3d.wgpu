//! The sky pass: Background gradients and panorama faces where X3D puts them.

use x3d_render::{Gpu, Shot, render_scene};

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

fn close(a: [u8; 3], b: [u8; 3], tol: u8) -> bool {
    a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= tol)
}

fn render(gpu: &Gpu, s: &x3d_scene::Scene) -> image::RgbaImage {
    render_scene(gpu, s, &Shot { size: SIZE, msaa: 1, ..Default::default() }).unwrap()
}

#[test]
fn sky_and_ground_gradients() {
    let Some(gpu) = gpu() else { return };
    // Looking straight at the horizon: red at the zenith → green at the horizon; blue ground below.
    let s = x3d_scene::parse_str(
        "<X3D><Scene><Viewpoint position='0 0 0' fieldOfView='1.5'/>
           <Background skyColor='1 0 0 0 1 0' skyAngle='1.5708' groundColor='0 0 1 0 0 1' groundAngle='1.5708'/>
         </Scene></X3D>",
    )
    .unwrap();
    let img = render(&gpu, &s);
    let (top, above, below) = (px(&img, 48, 0), px(&img, 48, 44), px(&img, 48, 60));
    // The top row looks about 47° from the zenith, half way along the ramp.
    assert!(top[0] > 100 && top[0] > above[0] + 60 && top[2] == 0, "towards the zenith, more red: {top:?}");
    assert!(above[1] > 200 && above[0] < 60, "just above the horizon, green: {above:?}");
    assert!(close(below, [0, 0, 255], 2), "the ground: {below:?}");
    x3d_render::validation::assert_clean("sky gradient");
}

#[test]
fn panorama_faces_sit_where_x3d_says() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("x3d-sky-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // Each face its own colour, its upper half bright and its lower half dark, so we can tell up from down.
    let faces = [
        ("front", [255, 0, 0]),
        ("back", [0, 255, 0]),
        ("left", [0, 0, 255]),
        ("right", [255, 255, 0]),
        ("top", [255, 0, 255]),
        ("bottom", [0, 255, 255]),
    ];
    for (name, c) in faces {
        let img = image::RgbaImage::from_fn(16, 16, |_, y| {
            let k = if y < 8 { 1 } else { 2 };
            image::Rgba([c[0] / k, c[1] / k, c[2] / k, 255])
        });
        img.save(dir.join(format!("{name}.png"))).unwrap();
    }
    let urls: String = faces.iter().map(|(f, _)| format!(" {f}Url='\"{f}.png\"'")).collect();
    let view = |orientation: &str| {
        let x3d = format!(
            "<X3D><Scene><Viewpoint position='0 0 0' orientation='{orientation}' fieldOfView='0.5'/>
               <Background{urls}/></Scene></X3D>"
        );
        std::fs::write(dir.join("s.x3d"), x3d).unwrap();
        render(&gpu, &x3d_scene::load(dir.join("s.x3d")).unwrap())
    };
    let looking = [
        ("0 1 0 0", [255, 0, 0]),         // −Z: front
        ("0 1 0 3.14159", [0, 255, 0]),   // +Z: back
        ("0 1 0 1.5708", [0, 0, 255]),    // −X: left
        ("0 1 0 -1.5708", [255, 255, 0]), // +X: right
    ];
    for (o, c) in looking {
        let img = view(o);
        let (up, down) = (px(&img, 48, 30), px(&img, 48, 66));
        assert!(close(up, c, 3), "{o}: upper half {up:?}, want {c:?}");
        assert!(close(down, c.map(|x| x / 2), 3), "{o}: lower half {down:?}");
    }
    // Straight up or down the view centre sits on the seam between the halves: check each side of it.
    for (o, c) in [("1 0 0 1.5708", [255, 0, 255]), ("1 0 0 -1.5708", [0, 255, 255])] {
        let img = view(o);
        let (a, b) = (px(&img, 48, 30), px(&img, 48, 66));
        let half = c.map(|x| x / 2);
        let ok = |p| close(p, c, 3) || close(p, half, 3);
        assert!(ok(a) && ok(b) && a != b, "{o}: {a:?} {b:?}, want {c:?} and its half");
    }
    std::fs::remove_dir_all(&dir).ok();
    x3d_render::validation::assert_clean("sky panorama");
}

#[test]
fn texture_background_and_missing_faces() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("x3d-tbg-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    image::RgbaImage::from_pixel(8, 8, image::Rgba([255, 128, 0, 255])).save(dir.join("f.png")).unwrap();
    // Only the front: the other directions show the sky colour.
    std::fs::write(
        dir.join("s.x3d"),
        "<X3D><Scene><Viewpoint position='0 0 0' orientation='0 1 0 0' fieldOfView='0.5'/>
           <TextureBackground skyColor='0 0 1'><ImageTexture containerField='frontTexture' url='\"f.png\"'/></TextureBackground>
         </Scene></X3D>",
    )
    .unwrap();
    let s = x3d_scene::load(dir.join("s.x3d")).unwrap();
    assert!(s.report.unsupported.is_empty(), "{:?}", s.report.unsupported);
    let img = render(&gpu, &s);
    assert!(close(px(&img, 48, 48), [255, 128, 0], 3), "{:?}", px(&img, 48, 48));
    std::fs::write(
        dir.join("s.x3d"),
        std::fs::read_to_string(dir.join("s.x3d")).unwrap().replace("0 1 0 0", "0 1 0 3.14159"),
    )
    .unwrap();
    let img = render(&gpu, &x3d_scene::load(dir.join("s.x3d")).unwrap());
    assert!(close(px(&img, 48, 48), [0, 0, 255], 3), "behind: the sky colour, {:?}", px(&img, 48, 48));
    std::fs::remove_dir_all(&dir).ok();
}
