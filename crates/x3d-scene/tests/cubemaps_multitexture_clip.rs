//! Cube map textures on surfaces, MultiTexture, and ClipPlane, as the loader sees them.

use std::path::PathBuf;

use glam::{Mat4, Vec3, Vec4};
use x3d_scene::{Reflection, parse_str};

fn demo() -> x3d_scene::Scene {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../scenes/22_reflections_clipping.x3d");
    x3d_scene::load(&path).unwrap()
}

#[test]
fn an_image_cube_map_is_cut_into_six_faces() {
    let s = demo();
    let r = s.draws[0].material.textures.reflection.as_ref().expect("a reflection");
    let Reflection::Faces(map) = r else { panic!("{r:?}") };
    assert!(map.faces.iter().all(|f| f.inline.is_some()));
    // The faces are distinct pictures (the cross held six).
    let distinct: std::collections::HashSet<_> = map.faces.iter().map(|f| f.path.clone()).collect();
    assert_eq!(distinct.len(), 6);
    assert_eq!(s.draws[0].material.diffuse, Vec3::ONE);
}

#[test]
fn a_generated_cube_map_is_drawn_live() {
    let s = demo();
    let Some(Reflection::Generated(g)) = s.draws[1].material.textures.reflection else {
        panic!("{:?}", s.draws[1].material.textures.reflection)
    };
    assert_eq!((g.size, g.update), (128, x3d_scene::CubeUpdate::Always));
    assert!(s.report.approximated.is_empty(), "{}", s.report);
    assert!(s.report.unsupported.is_empty() && s.report.ignored.is_empty(), "{}", s.report);
}

#[test]
fn a_multi_texture_keeps_its_stages_for_the_shader() {
    use x3d_scene::multitex::Mode;
    let s = demo();
    let t = &s.draws[2].material.textures;
    assert!(t.base.is_none());
    let m = t.multi.as_ref().expect("the stages");
    let modes: Vec<Mode> = m.0.stages.iter().map(|s| s.stage.rgb).collect();
    assert_eq!(modes, [Mode::Modulate, Mode::Modulate2x]);
    assert!(m.0.stages[1].texture.path.ends_with("textures/glow.png"));
}

#[test]
fn a_clip_plane_cuts_its_siblings_and_what_is_below_them() {
    let s = demo();
    assert_eq!(s.clip_planes.len(), 1);
    assert_eq!(s.clip_planes[0].plane, Vec4::new(0.0, -1.0, 0.0, 0.15));
    let clipped: Vec<usize> = (0..s.draws.len()).filter(|&i| !s.draws[i].clips.is_empty()).collect();
    assert_eq!(clipped, [3, 4], "the sphere and the cylinder, not the rod beside them");
}

#[test]
fn clip_planes_nest_and_a_disabled_one_cuts_nothing() {
    let s = parse_str(
        r#"<X3D><Scene>
          <Group><ClipPlane plane="1 0 0 0"/>
            <Shape><Box/></Shape>
            <Group><ClipPlane plane="0 1 0 0" enabled="false"/><ClipPlane plane="0 0 1 0"/><Shape><Sphere/></Shape></Group>
          </Group>
          <Shape><Cone/></Shape>
        </Scene></X3D>"#,
    )
    .unwrap();
    assert!(s.report.is_lossless(), "{}", s.report);
    let clips: Vec<Vec<u32>> = s.draws.iter().map(|d| d.clips.to_vec()).collect();
    assert_eq!(clips, [vec![0], vec![0, 2], vec![]]);
}

#[test]
fn a_clip_plane_moves_with_its_transform() {
    let c = x3d_scene::ClipPlane { plane: Vec4::new(0.0, 1.0, 0.0, 0.0), node: 0, enabled: true };
    // Lifted by 2: points above y = 2 are kept.
    let w = c.world(Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0)));
    assert!((w - Vec4::new(0.0, 1.0, 0.0, -2.0)).length() < 1e-5, "{w}");
    // Turned a quarter about z: the normal turns with it.
    let w = c.world(Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2));
    assert!((w - Vec4::new(-1.0, 0.0, 0.0, 0.0)).length() < 1e-5, "{w}");
}

#[test]
fn a_cube_map_stage_of_a_multi_texture_becomes_a_reflection() {
    let s = parse_str(
        r#"<X3D><Scene><Shape><Appearance><Material/>
          <MultiTexture mode='"MODULATE" "ADD"'>
            <PixelTexture image="1 1 3 0xff8040"/>
            <GeneratedCubeMapTexture/>
          </MultiTexture></Appearance><Sphere/></Shape></Scene></X3D>"#,
    )
    .unwrap();
    let t = &s.draws[0].material.textures;
    assert!(t.base.is_some());
    assert!(matches!(t.reflection, Some(Reflection::Generated(_))), "{:?}", t.reflection);
    assert!(t.reflect_add);
}
