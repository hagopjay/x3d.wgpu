//! 3D textures on ordinary shapes: Appearance.texture, default (bounding-box) coordinates,
//! TextureCoordinate3D / 4D, TextureTransform3D events, and DDS volumes.

use glam::{Mat4, Vec3};
use x3d_scene::runtime::Value;

fn scene(body: &str) -> x3d_scene::Scene {
    x3d_scene::parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

const PIX: &str =
    "<PixelTexture3D DEF='P' image='3 2 2 2 0xff0000 0x00ff00 0x0000ff 0xffffff 0x000000 0xffff00 0x00ffff 0xff00ff'/>";

fn texcoords(s: &x3d_scene::Scene, draw: usize) -> Vec<Vec3> {
    s.draws[draw].mesh.vertices.iter().map(|v| Vec3::from(v.texcoord)).collect()
}

#[test]
fn a_3d_texture_on_a_box_fills_its_bounding_box() {
    let s = scene(&format!(
        "<Shape><Appearance><Material diffuseColor='1 0 0'/>{PIX}</Appearance><Box size='2 4 6'/></Shape>"
    ));
    assert!(s.report.is_lossless(), "{}", s.report);
    let m = &s.draws[0].material;
    let v = m.textures.volume.as_ref().expect("the 3D texture is on the material");
    assert_eq!(v.0.size, [2, 2, 2]);
    // It replaces a classic Material's diffuse colour, as a 2D texture does.
    assert_eq!(m.diffuse, Vec3::ONE);
    // (0, 0, 0) at the minimum corner, (1, 1, 1) at the maximum, one axis each.
    for (v, tc) in s.draws[0].mesh.vertices.iter().zip(texcoords(&s, 0)) {
        let p = Vec3::from(v.position);
        let want = (p + Vec3::new(1.0, 2.0, 3.0)) / Vec3::new(2.0, 4.0, 6.0);
        assert!((tc - want).length() < 1e-5, "{p} → {tc}, want {want}");
    }
}

#[test]
fn def_use_shares_one_texture_and_explicit_coordinates_are_kept() {
    let s = scene(&format!(
        "<Shape><Appearance><Material/>{PIX}</Appearance><Sphere/></Shape>
         <Shape><Appearance><Material/><PixelTexture3D USE='P'/></Appearance>
           <IndexedFaceSet coordIndex='0 1 2 -1'><Coordinate point='0 0 0 1 0 0 0 1 0'/>
             <TextureCoordinate3D point='0.1 0.2 0.3  0.4 0.5 0.6  0.7 0.8 0.9'/></IndexedFaceSet></Shape>"
    ));
    assert!(s.report.is_lossless(), "{}", s.report);
    let (a, b) =
        (s.draws[0].material.textures.volume.as_ref().unwrap(), s.draws[1].material.textures.volume.as_ref().unwrap());
    assert!(std::sync::Arc::ptr_eq(&a.0, &b.0), "one upload for both");
    assert_eq!(s.textures_3d.len(), 1);
    let tc = texcoords(&s, 1);
    for want in [Vec3::new(0.1, 0.2, 0.3), Vec3::new(0.4, 0.5, 0.6), Vec3::new(0.7, 0.8, 0.9)] {
        assert!(tc.iter().any(|t| (*t - want).length() < 1e-6), "{want} missing from {tc:?}");
    }
}

#[test]
fn texture_coordinate_4d_divides_by_q() {
    let s = scene(&format!(
        "<Shape><Appearance><Material/>{PIX}</Appearance>
           <IndexedFaceSet coordIndex='0 1 2 -1'><Coordinate point='0 0 0 1 0 0 0 1 0'/>
             <TextureCoordinate4D point='1 2 3 4  0.5 0.5 0.5 1  2 2 2 0'/></IndexedFaceSet></Shape>"
    ));
    assert!(s.report.is_lossless(), "{}", s.report);
    let tc = texcoords(&s, 0);
    for want in [Vec3::new(0.25, 0.5, 0.75), Vec3::splat(0.5), Vec3::splat(2.0)] {
        assert!(tc.iter().any(|t| (*t - want).length() < 1e-6), "{want} missing from {tc:?}");
    }
}

#[test]
fn texture_transform_3d_takes_routes() {
    let mut s = scene(&format!(
        "<Shape><Appearance><Material/>{PIX}<TextureTransform3D DEF='T' scale='2 2 2'/></Appearance><Box/></Shape>
         <PositionInterpolator DEF='I' key='0 1' keyValue='0 0 0 0 0 1'/>
         <ROUTE fromNode='I' fromField='value_changed' toNode='T' toField='translation'/>"
    ));
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.draws[0].material.texture_matrix, Mat4::from_scale(Vec3::splat(2.0)));
    s.inject("T", "translation", Value::Vec3(Vec3::new(0.0, 0.0, 0.25)), 1.0);
    let m = s.draws[0].material.texture_matrix;
    // Translate first, then scale: r = 2 (r + 0.25).
    assert!((m.transform_point3(Vec3::ZERO) - Vec3::new(0.0, 0.0, 0.5)).length() < 1e-6, "{m}");
    s.inject("T", "rotation", Value::Rotation(glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)), 2.0);
    let m = s.draws[0].material.texture_matrix;
    assert!((m.transform_vector3(Vec3::X) - Vec3::new(0.0, 2.0, 0.0)).length() < 1e-5, "{m}");
}

#[test]
fn image_texture_3d_reads_a_dds_volume() {
    let dir = std::env::temp_dir().join(format!("x3d-dds-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let data: Vec<u8> = (0..4 * 3 * 2 * 2).map(|i| (i * 5) as u8).collect();
    std::fs::write(dir.join("v.dds"), x3d_scene::dds::to_dds([3, 2, 2], &data)).unwrap();
    std::fs::write(
        dir.join("s.x3d"),
        "<X3D><Scene><Shape><Appearance><ImageTexture3D url='\"v.dds\"'/></Appearance><Box/></Shape></Scene></X3D>",
    )
    .unwrap();
    let s = x3d_scene::load(dir.join("s.x3d")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(s.report.is_lossless(), "{}", s.report);
    let v = s.draws[0].material.textures.volume.as_ref().unwrap();
    assert_eq!((v.0.size, &v.0.data), ([3, 2, 2], &data));
}

#[test]
fn the_demo_scenes_load_cleanly() {
    for name in ["43_texture3d_shapes.x3d", "44_texture3d_dds_coords.x3d"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes").join(name);
        let s = x3d_scene::load(&path).unwrap();
        assert!(s.report.is_lossless(), "{name}: {}", s.report);
        assert!(s.draws.iter().all(|d| d.material.textures.volume.is_some()), "{name}");
    }
}
