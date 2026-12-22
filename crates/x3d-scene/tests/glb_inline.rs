//! `<Inline>` of a `.glb` mesh file: from a folder and from bytes the host hands over, with its materials.
#![cfg(feature = "gltf")]

use x3d_scene::{LoadOptions, Scene};

/// One triangle whose material is red and has an embedded (empty) image as its base texture.
fn glb() -> Vec<u8> {
    let mut json = br#"{"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
        "materials":[{"pbrMetallicRoughness":{"baseColorFactor":[1,0,0,1],"baseColorTexture":{"index":0}}}],
        "textures":[{"source":0}],"images":[{"bufferView":1,"mimeType":"image/png"}],
        "buffers":[{"byteLength":40}],
        "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":4}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}]}"#
        .to_vec();
    json.resize(json.len().next_multiple_of(4), b' ');
    let mut bin: Vec<u8> = [0.0f32, 0., 0., 1., 0., 0., 0., 1., 0.].iter().flat_map(|x| x.to_le_bytes()).collect();
    bin.extend([1, 2, 3, 4]);
    let mut out = b"glTF".to_vec();
    for n in [2, 12 + 8 + json.len() + 8 + bin.len(), json.len()] {
        out.extend((n as u32).to_le_bytes());
    }
    out.extend(b"JSON");
    out.extend(&json);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(&bin);
    out
}

const SCENE: &str = r#"<X3D version='4.0'><Scene><Inline url='"./red.glb"'/></Scene></X3D>"#;

fn check(scene: &Scene) {
    assert_eq!(scene.draws.len(), 1, "{:?}", scene.report);
    let m = &scene.draws[0].material;
    assert_eq!(m.diffuse.to_array(), [1.0, 0.0, 0.0]);
    assert!(m.pbr.is_some());
    let base = m.textures.base.as_ref().expect("the embedded image is the base texture");
    assert_eq!(base.inline.as_deref(), Some(&[1u8, 2, 3, 4][..]));
}

#[test]
fn a_handed_over_glb_keeps_its_material() {
    x3d_scene::spz::provide("red.glb", glb());
    check(&x3d_scene::parse_str_with(SCENE, &LoadOptions::default()).unwrap());
}

#[test]
fn a_glb_next_to_the_scene_keeps_its_material() {
    let dir = std::env::temp_dir().join(format!("x3d-glb-inline-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("red.glb"), glb()).unwrap();
    let scene = x3d_scene::parse_str_in(SCENE, &dir, &LoadOptions::default());
    std::fs::remove_dir_all(&dir).unwrap();
    check(&scene.unwrap());
}
