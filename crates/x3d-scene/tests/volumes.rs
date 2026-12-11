//! VolumeData, SegmentedVolumeData, IsoSurfaceVolumeData, their styles and the 3D textures they read.

use x3d_scene::volume::{Kind, Projection, StyleOp};

fn scene(name: &str) -> x3d_scene::Scene {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes").join(name);
    x3d_scene::load(&path).unwrap()
}

#[test]
fn styles_scene_shares_one_texture_and_keeps_every_style() {
    let s = scene("34_volume_styles.x3d");
    assert_eq!(s.textures_3d.len(), 1, "DEF/USE share the phantom");
    let t = &s.textures_3d[0];
    assert_eq!((t.size, t.components, t.nearest), ([64, 64, 64], 1, false));
    assert_eq!(s.volumes.len(), 8);
    assert!(s.volumes.iter().all(|v| v.voxels == 0 && v.kind == Kind::Plain));
    assert!(s.volumes[0].ops.is_empty());
    assert_eq!(s.volumes[1].ops, vec![StyleOp::OpacityMap { transfer: true }]);
    assert!(s.volumes[1].transfer.is_some());
    // The composed style: opacity map, shading, edge, in order, as one run.
    let composed = &s.volumes[7];
    assert_eq!(composed.runs, vec![(0, 3)]);
    assert!(matches!(composed.ops[1], StyleOp::Shaded { lighting: true, material: true, .. }));
    assert!(s.report.unsupported.is_empty(), "{:?}", s.report.unsupported);
    assert!(s.bounds().size().x > 8.0, "volumes count in the scene's bounds");
}

#[test]
fn segments_iso_projection_blend_and_composed_textures() {
    let s = scene("35_volume_segments_iso.x3d");
    assert_eq!(s.volumes.len(), 6);
    let Kind::Segmented { ids: Some(ids), enabled } = &s.volumes[0].kind else { panic!("segmented") };
    assert!(s.textures_3d[*ids as usize].nearest, "TextureProperties NEAREST_PIXEL");
    assert_eq!(enabled, &[true, false, true, true]);
    assert_eq!(s.volumes[0].runs.len(), 4);
    assert_eq!(s.volumes[1].kind, Kind::Iso { values: vec![0.15, 0.6], tolerance: 0.0 });
    assert_eq!(s.volumes[2].kind, Kind::Projection { mode: Projection::Max, threshold: 0.0 });
    assert!(matches!(s.volumes[3].ops[0], StyleOp::Blended { .. }));
    let composed = &s.textures_3d[s.volumes[4].voxels as usize];
    assert_eq!((composed.size, composed.components), ([2, 2, 4], 4));
    let pixel = &s.textures_3d[s.volumes[5].voxels as usize];
    assert_eq!((pixel.size, pixel.components, pixel.nearest), ([4, 4, 4], 2, true));
    assert!(s.report.unsupported.is_empty(), "{:?}", s.report.unsupported);
}

#[test]
fn a_volume_without_voxels_is_reported() {
    let s = x3d_scene::parse_str("<X3D><Scene><VolumeData/><VolumeData><PixelTexture3D containerField='voxels' image='1 2 1'/></VolumeData></Scene></X3D>").unwrap();
    assert!(s.volumes.is_empty());
    assert_eq!(s.report.warnings.len(), 3, "{:?}", s.report.warnings);
}

#[test]
fn support_rows() {
    use x3d_scene::support::{Support, static_support};
    for n in [
        "VolumeData",
        "IsoSurfaceVolumeData",
        "BlendedVolumeStyle",
        "PixelTexture3D",
        "ImageTexture3D",
        "ComposedTexture3D",
    ] {
        assert_eq!(static_support(n), Support::Drawn, "{n}");
    }
}
