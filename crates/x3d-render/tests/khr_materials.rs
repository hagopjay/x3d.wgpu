//! glTF material extensions on PhysicalMaterial (ior, specular, clearcoat, sheen, emissive strength):
//! read from metadata, and each one changes the picture the way glTF says.

use image::RgbaImage;
use x3d_render::{Gpu, Shot, render_scene};
use x3d_scene::parse_str;

const SIZE: (u32, u32) = (160, 160);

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

fn khr(ext: &str, props: &[(&str, &str)]) -> String {
    let floats: String =
        props.iter().map(|(n, v)| format!("<MetadataFloat containerField='value' name='{n}' value='{v}'/>")).collect();
    format!("<MetadataSet containerField='metadata' name='KHR_materials_{ext}'>{floats}</MetadataSet>")
}

/// A sphere of `material` (attributes, then children) lit by one light from the upper left behind the camera.
fn sphere(attrs: &str, children: &str) -> String {
    format!(
        "<X3D><Scene><NavigationInfo headlight='false'/><Viewpoint position='0 0 4.2'/>
           <Background skyColor='0 0 0'/>
           <DirectionalLight direction='0.3 -0.4 -1' intensity='2.5'/>
           <Shape><Appearance><PhysicalMaterial {attrs}>{children}</PhysicalMaterial></Appearance>
             <Sphere/></Shape></Scene></X3D>"
    )
}

fn render(gpu: &Gpu, x3d: &str) -> RgbaImage {
    let s = parse_str(x3d).unwrap();
    render_scene(gpu, &s, &Shot { size: SIZE, msaa: 4, ..Default::default() }).unwrap()
}

fn luma(i: &RgbaImage, x: u32, y: u32) -> f32 {
    let p = i.get_pixel(x, y);
    0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2])
}

fn brightest(i: &RgbaImage) -> f32 {
    (0..SIZE.1).flat_map(|y| (0..SIZE.0).map(move |x| (x, y))).map(|(x, y)| luma(i, x, y)).fold(0.0, f32::max)
}

/// Mean luma over a ring of pixels just inside the sphere's silhouette (grazing view).
fn rim(i: &RgbaImage) -> f32 {
    let (cx, cy) = (SIZE.0 as f32 / 2.0, SIZE.1 as f32 / 2.0);
    // Find the silhouette radius along +x (the first black pixel).
    let r =
        (0..SIZE.0 / 2).find(|&dx| luma(i, (cx as u32 + dx).min(SIZE.0 - 1), cy as u32) < 1.0).unwrap_or(SIZE.0 / 2);
    let r = r as f32 - 2.5;
    let n = 64;
    (0..n)
        .map(|k| {
            let a = k as f32 / n as f32 * std::f32::consts::TAU;
            luma(i, (cx + r * a.cos()) as u32, (cy + r * a.sin()) as u32)
        })
        .sum::<f32>()
        / n as f32
}

const BASE: &str = "baseColor='0.5 0.05 0.05' metallic='0' roughness='0.6'";

#[test]
fn the_extensions_are_read_from_metadata() {
    let s = parse_str(&sphere(
        "baseColor='1 1 1' metallic='0' emissiveColor='0.1 0.2 0.3'",
        &[
            khr("ior", &[("ior", "1.33")]),
            khr("specular", &[("specularFactor", "0.5"), ("specularColorFactor", "1 0.5 0.25")]),
            khr("clearcoat", &[("clearcoatFactor", "0.8"), ("clearcoatRoughnessFactor", "0.1")]),
            khr("sheen", &[("sheenColorFactor", "0.9 0.8 0.7"), ("sheenRoughnessFactor", "0.4")]),
            khr("emissive_strength", &[("emissiveStrength", "5")]),
            khr("iridescence", &[("iridescenceFactor", "1")]),
        ]
        .concat(),
    ))
    .unwrap();
    let m = &s.draws[0].material;
    let p = m.pbr.unwrap();
    assert_eq!((p.ior, p.specular, p.clearcoat, p.clearcoat_roughness), (1.33, 0.5, 0.8, 0.1));
    assert_eq!(p.specular_color, glam::Vec3::new(1.0, 0.5, 0.25));
    assert_eq!((p.sheen_color, p.sheen_roughness), (glam::Vec3::new(0.9, 0.8, 0.7), 0.4));
    assert!((m.emissive - glam::Vec3::new(0.5, 1.0, 1.5)).length() < 1e-6, "{}", m.emissive);
    assert!(
        s.report.unsupported.contains_key("PhysicalMaterial KHR_materials_iridescence"),
        "{:?}",
        s.report.unsupported
    );
    assert!(s.report.unsupported.keys().all(|k| !k.starts_with("Metadata")), "{:?}", s.report.unsupported);
}

#[test]
fn each_extension_changes_the_picture_the_gltf_way() {
    let Some(gpu) = gpu() else { return };
    let plain = render(&gpu, &sphere(BASE, ""));

    // Clearcoat: a sharp extra highlight on a rough base.
    let coat = render(
        &gpu,
        &sphere(BASE, &khr("clearcoat", &[("clearcoatFactor", "1"), ("clearcoatRoughnessFactor", "0.05")])),
    );
    assert!(brightest(&coat) > brightest(&plain) + 40.0, "coat {} vs {}", brightest(&coat), brightest(&plain));

    // Sheen: a bright rim at grazing angles; the middle stays about the same.
    let sheen =
        render(&gpu, &sphere(BASE, &khr("sheen", &[("sheenColorFactor", "1 1 1"), ("sheenRoughnessFactor", "0.5")])));
    assert!(rim(&sheen) > rim(&plain) + 8.0, "rim {} vs {}", rim(&sheen), rim(&plain));
    let (cx, cy) = (SIZE.0 / 2, SIZE.1 / 2);
    assert!((luma(&sheen, cx, cy) - luma(&plain, cx, cy)).abs() < 12.0);

    // specularFactor 0 and ior 1 both take the dielectric highlight away; ior 2.4 (diamond) makes it stronger.
    let no_spec = render(&gpu, &sphere(BASE, &khr("specular", &[("specularFactor", "0")])));
    let ior_1 = render(&gpu, &sphere(BASE, &khr("ior", &[("ior", "1")])));
    let diamond = render(&gpu, &sphere(BASE, &khr("ior", &[("ior", "2.4")])));
    assert!(brightest(&no_spec) < brightest(&plain) - 5.0, "{} vs {}", brightest(&no_spec), brightest(&plain));
    assert!((brightest(&ior_1) - brightest(&no_spec)).abs() < 3.0, "ior 1 has F0 = 0");
    assert!(brightest(&diamond) > brightest(&plain) + 5.0, "{} vs {}", brightest(&diamond), brightest(&plain));

    // Emissive strength multiplies the emissive colour.
    let glow = |k: &str| {
        render(
            &gpu,
            &sphere(
                "baseColor='0 0 0' metallic='0' emissiveColor='0.05 0.05 0.05'",
                &khr("emissive_strength", &[("emissiveStrength", k)]),
            ),
        )
    };
    let (dim, bright) = (glow("1"), glow("8"));
    assert!(luma(&bright, cx, cy) > luma(&dim, cx, cy) * 2.0, "{} vs {}", luma(&bright, cx, cy), luma(&dim, cx, cy));
    if let Some(dir) = std::env::var_os("X3D_SAVE_KHR") {
        for (name, img) in [("plain", &plain), ("coat", &coat), ("sheen", &sheen), ("diamond", &diamond)] {
            img.save(std::path::Path::new(&dir).join(format!("khr-{name}.png"))).unwrap();
        }
    }
    x3d_render::validation::assert_clean("khr materials");
}
