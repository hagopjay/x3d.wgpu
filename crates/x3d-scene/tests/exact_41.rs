//! The last X3D 4.1 approximations, made exact: TwoSidedMaterial's back, TextureCoordinateGenerator's modes.

use x3d_scene::access::Field;
use x3d_scene::parse_str;
use x3d_scene::runtime::Value;
use x3d_scene::scene::TexGenMode;

fn scene(body: &str) -> x3d_scene::Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

#[test]
fn two_sided_material_keeps_its_back_and_routes_reach_it() {
    let mut s = scene(
        "<Shape><Appearance><TwoSidedMaterial DEF='M' separateBackColor='true' diffuseColor='1 0 0'
           backDiffuseColor='0 0 1' backTransparency='0.25' backShininess='0.5'/></Appearance><Box solid='false'/></Shape>
         <TimeSensor DEF='T' cycleInterval='2' loop='true'/>
         <ColorInterpolator DEF='C' key='0 1' keyValue='0 1 0 0 1 0'/>
         <ROUTE fromNode='T' fromField='fraction_changed' toNode='C' toField='set_fraction'/>
         <ROUTE fromNode='C' fromField='value_changed' toNode='M' toField='set_backDiffuseColor'/>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    let b = s.draws[0].material.back.unwrap();
    assert!(b.separate && b.diffuse == glam::Vec3::Z && b.transparency == 0.25 && b.shininess == 0.5, "{b:?}");
    assert!(s.draws[0].material.is_transparent(), "a see-through back makes the shape blended");
    s.advance(0.0);
    s.advance(1.0);
    assert_eq!(s.draws[0].material.back.unwrap().diffuse, glam::Vec3::Y);
    let id = s.animation.names.iter().position(|n| n == "M").unwrap() as u32;
    assert_eq!(
        s.read_field(&s.animation.nodes, id, "backDiffuseColor"),
        Some(Field::Value(Value::Vec3(glam::Vec3::Y)))
    );
}

#[test]
fn every_generator_mode_is_made_on_the_gpu() {
    let modes = [
        ("SPHERE", TexGenMode::Sphere),
        ("CAMERASPACENORMAL", TexGenMode::CameraSpaceNormal),
        ("CAMERASPACEPOSITION", TexGenMode::CameraSpacePosition),
        ("CAMERASPACEREFLECTIONVECTOR", TexGenMode::CameraSpaceReflectionVector),
        ("SPHERE-LOCAL", TexGenMode::SphereLocal),
        ("COORD-EYE", TexGenMode::CoordEye),
        ("NOISE", TexGenMode::Noise),
        ("NOISE-EYE", TexGenMode::NoiseEye),
        ("SPHERE-REFLECT", TexGenMode::SphereReflect),
        ("SPHERE-REFLECT-LOCAL", TexGenMode::SphereReflectLocal),
    ];
    for (name, mode) in modes {
        let s = scene(&format!(
            "<Shape><Appearance><Material/></Appearance><Sphere><TextureCoordinateGenerator mode='{name}' parameter='2 3'/></Sphere></Shape>"
        ));
        assert!(s.report.is_lossless(), "{name}: {}", s.report);
        let g = s.draws[0].mesh.texgen.unwrap_or_else(|| panic!("{name}"));
        assert_eq!(g.mode, mode);
        if mode == TexGenMode::Noise {
            assert_eq!(g.parameter, [2.0, 3.0, 1.0, 0.0, 0.0, 0.0], "missing parameters take the defaults");
        }
    }
    // COORD is baked into the vertices, as before.
    let s = scene("<Shape><Sphere><TextureCoordinateGenerator mode='COORD'/></Sphere></Shape>");
    assert!(s.draws[0].mesh.texgen.is_none() && s.report.is_lossless());
}

#[test]
fn acoustic_surfaces_echo_from_mirror_images_and_let_sound_through() {
    use glam::Vec3;
    use x3d_scene::sound::{SPEED_OF_SOUND, listener, paths};
    // A floor 2 m below, and a half-open wall between source and listener.
    let s = scene(
        "<Shape><Appearance><AcousticProperties specular='0.64' absorption='0.2'/></Appearance>
           <IndexedFaceSet solid='false' coordIndex='0 1 2 3 -1'><Coordinate point='-50 -2 -50 50 -2 -50 50 -2 50 -50 -2 50'/></IndexedFaceSet></Shape>
         <Shape><Appearance><AcousticProperties refraction='0.25' specular='0.1'/></Appearance>
           <IndexedFaceSet solid='false' coordIndex='0 1 2 3 -1'><Coordinate point='0 -1 -5 0 -1 5 0 5 5 0 5 -5'/></IndexedFaceSet></Shape>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    let (src, ear) = (Vec3::new(-3.0, 0.0, 0.0), Vec3::new(3.0, 0.0, 0.0));
    let p = paths(&s, src, ear);
    // Through the wall: √0.25 of the amplitude.
    assert!((p.transmission - 0.5).abs() < 1e-6, "{}", p.transmission);
    // Off the floor: the image is 4 m below the source and the path √(36 + 16) long. Both legs pass under the
    // wall (it starts at y = −1; they meet the floor at x = 0, y = −2), so nothing dims them.
    let floor =
        p.echoes.iter().find(|e| (e.image - Vec3::new(-3.0, -4.0, 0.0)).length() < 1e-4).expect("the floor echo");
    let delay = ((52f32).sqrt() - 6.0) / SPEED_OF_SOUND;
    assert!((floor.delay - delay).abs() < 1e-6, "{} vs {delay}", floor.delay);
    assert!((floor.gain - 0.64f32.sqrt()).abs() < 1e-5, "{}", floor.gain);
    // The wall reflects nothing back to a listener on its other side.
    assert!(p.echoes.iter().all(|e| (e.image - Vec3::new(3.0, 0.0, 0.0)).length() > 1e-3));
    // Without a ListenerPointSource the camera listens.
    assert_eq!(listener(&s, Vec3::ONE), Vec3::ONE);
}

#[test]
fn every_multi_texture_coordinate_set_reaches_its_stage() {
    let s = scene(
        "<Shape><Appearance><Material/>
           <MultiTexture mode='\"MODULATE\" \"ADD\" \"MODULATE\"'>
             <PixelTexture image='1 1 3 0xFF0000'/><PixelTexture image='1 1 3 0x00FF00'/><PixelTexture image='1 1 3 0x0000FF'/>
           </MultiTexture>
           <MultiTextureTransform><TextureTransform/><TextureTransform scale='2 2'/></MultiTextureTransform></Appearance>
           <IndexedFaceSet coordIndex='0 1 2 -1'><Coordinate point='0 0 0 1 0 0 0 1 0'/>
             <MultiTextureCoordinate><TextureCoordinate point='0 0 1 0 0 1'/><TextureCoordinate point='5 5 6 5 5 6'/>
               <TextureCoordinateGenerator mode='SPHERE'/></MultiTextureCoordinate></IndexedFaceSet></Shape>",
    );
    assert!(s.report.is_lossless(), "{}", s.report);
    let m = &s.draws[0].mesh;
    assert_eq!(m.texcoord_sets, 3);
    assert_eq!(m.set_texgen, [None, Some(TexGenMode::Sphere), None]);
    let second: Vec<[f32; 3]> = m.extra.iter().map(|e| e.sets[0]).collect();
    assert_eq!(second, [[5.0, 5.0, 0.0], [6.0, 5.0, 0.0], [5.0, 6.0, 0.0]]);
    // Each stage keeps its own transform: the third repeats the last one.
    let multi = s.draws[0].material.textures.multi.as_ref().unwrap();
    let scale = |i: usize| multi.0.stages[i].matrix.x_axis.x;
    assert_eq!([scale(0), scale(1), scale(2)], [1.0, 2.0, 2.0]);
    assert_eq!(s.draws[0].material.texture_matrix, glam::Mat4::IDENTITY);
}
