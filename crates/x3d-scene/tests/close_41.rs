//! Closing X3D 4.1 coverage: nodes the support table used to call skipped, and the 4.1 additions.

fn scene(body: &str) -> x3d_scene::Scene {
    x3d_scene::parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

#[test]
fn texture_properties_set_boundary_modes_and_filter() {
    let s = scene(
        "<Shape><Appearance><PixelTexture image='2 1 3 0xff0000 0x0000ff'>
           <TextureProperties boundaryModeS='CLAMP_TO_EDGE' boundaryModeT='REPEAT' magnificationFilter='AVG_PIXEL'/>
         </PixelTexture></Appearance><Box/></Shape>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    let t = s.draws[0].material.textures.base.as_ref().unwrap();
    assert!(!t.repeat_s && t.repeat_t && !t.nearest, "{t:?}");

    let s = scene(
        "<Shape><Appearance><PixelTexture image='1 1 1 0xff' repeatS='false'>
           <TextureProperties boundaryModeS='MIRRORED_REPEAT' borderWidth='1'/></PixelTexture></Appearance><Box/></Shape>",
    );
    let t = s.draws[0].material.textures.base.as_ref().unwrap();
    assert!(t.repeat_s);
    assert_eq!(s.report.approximated.len(), 2, "{}", s.report);
}

#[test]
fn handled_nodes_are_not_counted_as_skipped() {
    let s = scene(
        "<ProtoDeclare name='P'><ProtoBody><Shape><Box/></Shape></ProtoBody></ProtoDeclare>
         <ProtoInstance name='P'/>
         <Shape><IndexedFaceSet coordIndex='0 1 2'><CoordinateDouble point='0 0 0 1 0 0 0 1 0'/></IndexedFaceSet></Shape>
         <Shape><Appearance><PixelTexture image='1 1 1 0xff'/>
           <MultiTextureTransform><TextureTransform scale='2 2'/></MultiTextureTransform></Appearance><Box/></Shape>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.draws.len(), 3);
    assert_eq!(s.draws[2].material.texture_matrix, glam::Mat4::from_scale(glam::Vec3::new(2.0, 2.0, 1.0)));
}
