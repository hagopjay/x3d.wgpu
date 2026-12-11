//! ParticleSystem emitters beyond a point, bounding geometry, geometry types and textures.

use x3d_scene::{EmitterShape, ParticleGeometry};

#[test]
fn scene_37_reads_every_emitter() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes/37_particle_emitters.x3d");
    let s = x3d_scene::load(&path).unwrap();
    assert_eq!(s.particles.len(), 4);
    let [sparks, bubbles, dust, fountain] = &s.particles[..] else { unreachable!() };
    assert!(matches!(&sparks.emitter, EmitterShape::Polyline(v) if v.len() == 6), "3 segments");
    assert_eq!(sparks.geometry, ParticleGeometry::Line);
    assert_eq!(sparks.ramp.len(), 3);
    assert!(matches!(&bubbles.emitter, EmitterShape::Surface(v) if v.len() > 300 && v.len() % 3 == 0));
    assert_eq!(bubbles.bounds.len(), 36, "a box: 12 triangles");
    assert_eq!(bubbles.cos_cone, 1.0, "along the normals");
    assert!(matches!(&dust.emitter, EmitterShape::Volume(v) if v.len() == 36));
    assert_eq!(dust.geometry, ParticleGeometry::Point);
    assert!(dust.drag > 0.0);
    assert_eq!(fountain.bounds.len(), 6, "a plane: 2 triangles");
    assert!(fountain.texture.is_some());
    assert_eq!(fountain.tex_ramp.len(), 4);
    assert_eq!(fountain.tex_ramp[1], (0.25, glam::Vec4::new(0.5, 0.5, 1.0, 1.0)));
    assert!(s.report.unsupported.is_empty(), "{:?}", s.report.unsupported);
}

#[test]
fn an_emitter_without_a_shape_emits_at_its_position() {
    let s = x3d_scene::parse_str(
        "<X3D><Scene><ParticleSystem><PolylineEmitter position='1 2 3'/></ParticleSystem></Scene></X3D>",
    )
    .unwrap();
    assert_eq!(s.particles[0].emitter, EmitterShape::Point);
    assert_eq!(s.particles[0].position, glam::Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(s.report.warnings.len(), 1);
}
