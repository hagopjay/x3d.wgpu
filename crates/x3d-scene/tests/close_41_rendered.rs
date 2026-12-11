//! X3D 4.1 nodes closed late, as the loader reads them.

use x3d_scene::parse_str;

#[test]
fn a_rendered_texture_finds_its_viewpoint_where_it_stands() {
    let s = parse_str(
        "<X3D><Scene>
           <Transform translation='10 0 0' rotation='0 1 0 1.5707963'>
             <Viewpoint DEF='Cam' position='0 0 5' fieldOfView='0.5'/>
           </Transform>
           <Shape DEF='Screen'><Appearance><RenderedTexture DEF='RT' update='NEXT_FRAME_ONLY' dimensions='320 200'>
             <Viewpoint USE='Cam' containerField='viewpoint'/>
             <Shape USE='Other' containerField='excludeNodes'/>
           </RenderedTexture></Appearance><Box/></Shape>
           <Shape DEF='Other'><Appearance><RenderedTexture USE='RT'/></Appearance><Sphere/></Shape>
           <Shape DEF='Third'><Box/></Shape>
         </Scene></X3D>",
    )
    .unwrap();
    assert_eq!(s.rendered_textures.len(), 1, "DEF/USE share one texture");
    let r = &s.rendered_textures[0];
    assert_eq!((r.width, r.height), (320, 200));
    assert_eq!(r.update, x3d_scene::CubeUpdate::NextFrameOnly);
    // The Viewpoint at (0 0 5) inside a Transform moved to x = 10 and turned 90° about Y: (15, 0, 0).
    assert!(r.viewpoint.position.distance(glam::Vec3::new(15.0, 0.0, 0.0)) < 1e-4, "{}", r.viewpoint.position);
    assert!((r.viewpoint.field_of_view - 0.5).abs() < 1e-6);
    // The excluded Shape is the second draw.
    assert_eq!(r.exclude, vec![1]);
    // Both draws show it.
    let shown: Vec<_> = s
        .draws
        .iter()
        .map(|d| d.material.textures.base.as_ref().and_then(x3d_scene::TextureRef::rendered_id))
        .collect();
    assert_eq!(shown, vec![Some(r.id), Some(r.id), None]);
    assert!(s.report.unsupported.is_empty(), "{:?}", s.report.unsupported);
}

#[test]
fn a_rendered_texture_is_bounded_and_says_what_it_approximates() {
    let s = parse_str(
        "<X3D><Scene><Shape><Appearance>
           <RenderedTexture dimensions='100000 -5' depthMap='true'>
             <Group containerField='scene'/>
           </RenderedTexture></Appearance><Box/></Shape></Scene></X3D>",
    )
    .unwrap();
    let r = &s.rendered_textures[0];
    assert_eq!((r.width, r.height), (x3d_scene::RenderedTexture::MAX_SIZE, 1));
    // No viewpoint: X3D's default camera.
    assert_eq!(r.viewpoint.position, glam::Vec3::new(0.0, 0.0, 10.0));
    let approximated = format!("{:?}", s.report.approximated);
    assert!(approximated.contains("depthMap") && approximated.contains("RenderedTexture scene"), "{approximated}");
}

#[test]
fn rendered_texture_is_drawn_in_the_support_table() {
    assert_eq!(x3d_scene::support::static_support("RenderedTexture"), x3d_scene::support::Support::Drawn);
}
