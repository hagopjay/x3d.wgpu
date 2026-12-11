//! TextureProjector, TextureProjectorParallel and GeneratedCubeMapTexture, as the loader sees them.

use glam::{Vec3, Vec4};
use x3d_scene::projector::Volume;
use x3d_scene::{CubeUpdate, Reflection, parse_str};

#[test]
fn projectors_keep_their_fields_and_their_place() {
    let s = parse_str(
        r#"<X3D><Scene>
          <Transform translation="1 2 3">
            <TextureProjector location="0 0 5" direction="0 0 -1" fieldOfView="0.5" nearDistance="0.5"
                              color="1 0.5 0" intensity="2" shadows="true" shadowIntensity="0.25">
              <PixelTexture image="1 1 3 0x00ff00"/>
            </TextureProjector>
          </Transform>
          <Group>
            <TextureProjectorParallel global="false" fieldOfView="-2 -1 2 1" on="false">
              <PixelTexture image="1 1 3 0xff0000"/>
            </TextureProjectorParallel>
            <Shape><Box/></Shape>
          </Group>
          <Shape><Sphere/></Shape>
        </Scene></X3D>"#,
    )
    .unwrap();
    assert_eq!(s.projectors.len(), 2, "{}", s.report);
    let (a, b) = (&s.projectors[0], &s.projectors[1]);
    assert_eq!(a.volume, Volume::Perspective { field_of_view: 0.5 });
    assert_eq!((a.location, a.direction, a.near, a.far), (Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z, 0.5, -1.0));
    assert_eq!((a.color, a.intensity, a.shadows, a.shadow_intensity), (Vec3::new(1.0, 0.5, 0.0), 2.0, true, 0.25));
    assert!(a.texture.is_some() && a.scope.is_none() && a.on);
    // It hangs from its Transform: placed, it stands at (1, 2, 8).
    let world = s.nodes[a.node as usize].world;
    assert!((a.placed(world).0 - Vec3::new(1.0, 2.0, 8.0)).length() < 1e-5);
    assert_eq!(b.volume, Volume::Parallel { rect: Vec4::new(-2.0, -1.0, 2.0, 1.0) });
    assert!(!b.on);
    // Scoped: it reaches the Box beside it, not the Sphere outside its group.
    let scope = b.scope.expect("global='false' opens a scope");
    assert!(s.draws[0].scopes.contains(&scope) && !s.draws[1].scopes.contains(&scope));
    assert!(s.report.unsupported.is_empty(), "{}", s.report);
}

#[test]
fn a_projector_without_a_picture_says_so() {
    let s = parse_str("<X3D><Scene><TextureProjector/></Scene></X3D>").unwrap();
    assert_eq!(s.projectors.len(), 1);
    assert!(s.projectors[0].texture.is_none());
    assert!(!s.report.warnings.is_empty(), "{}", s.report);
}

#[test]
fn generated_cubes_are_told_apart_and_shared_by_use() {
    let s = parse_str(
        r#"<X3D><Scene>
          <Shape><Appearance><Material/><GeneratedCubeMapTexture DEF="G" update="NEXT_FRAME_ONLY" size="100"/></Appearance><Sphere/></Shape>
          <Shape><Appearance><Material/><GeneratedCubeMapTexture USE="G"/></Appearance><Box/></Shape>
          <Shape><Appearance><Material/><GeneratedCubeMapTexture size="2000"/></Appearance><Cone/></Shape>
        </Scene></X3D>"#,
    )
    .unwrap();
    let cube = |i: usize| match s.draws[i].material.textures.reflection {
        Some(Reflection::Generated(g)) => g,
        ref r => panic!("{r:?}"),
    };
    let (a, b, c) = (cube(0), cube(1), cube(2));
    assert_eq!(a, b, "USE shares the DEF'd cube");
    assert_ne!(a.id, c.id);
    assert_eq!((a.size, a.update), (128, CubeUpdate::NextFrameOnly), "100 rounds up to a power of two");
    assert_eq!((c.size, c.update), (1024, CubeUpdate::None), "capped, and NONE by default");
}

#[test]
fn the_support_table_counts_them_as_drawn() {
    use x3d_scene::support::{Support, static_support as support};
    for n in ["TextureProjector", "TextureProjectorParallel", "GeneratedCubeMapTexture"] {
        assert_eq!(support(n), Support::Drawn, "{n}");
    }
}
