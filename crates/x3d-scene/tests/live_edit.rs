//! Live edits (Scene::set_field): what an editor outside the scene writes, with no ROUTE firing and no clock running.

use glam::{Quat, Vec3};
use x3d_scene::runtime::{AnimNode, Value};

// Nul never fires: its ROUTEs only put M and P in the event graph, which is where set_field looks.
const SCENE: &str = "<X3D version='4.0'><Scene>
<PositionInterpolator DEF='Nul' key='0 1' keyValue='0 0 0 0 0 0'/><ColorInterpolator DEF='NulC' key='0 1' keyValue='0 0 0 0 0 0'/>
<Transform DEF='M' translation='1 2 3'><Shape><Appearance><PhysicalMaterial DEF='P' baseColor='1 0 0'/></Appearance><Box/></Shape></Transform>
<ROUTE fromNode='Nul' fromField='value_changed' toNode='M' toField='translation'/>
<ROUTE fromNode='NulC' fromField='value_changed' toNode='P' toField='baseColor'/>
</Scene></X3D>";

fn handle(s: &x3d_scene::Scene, name: &str) -> u32 {
    s.animation.names.iter().position(|n| n == name).unwrap() as u32
}

#[test]
fn a_transform_edit_moves_the_world_matrix_and_survives_the_next_frame() {
    let mut s = x3d_scene::parse_str(SCENE).unwrap();
    let m = handle(&s, "M");
    let mut c = s.set_field(m, "translation", Value::Vec3(Vec3::new(4.0, 5.0, 6.0)));
    c.transforms |= s.set_field(m, "rotation", Value::Rotation(Quat::from_rotation_z(1.0))).transforms;
    s.finish_edits(&c);
    assert!(c.transforms);
    s.advance(1.0);
    let AnimNode::Target(x3d_scene::runtime::Target::Transform { nodes, .. }) = &s.animation.nodes[m as usize] else {
        panic!("M is a Transform")
    };
    let w = s.nodes[nodes[0] as usize].world;
    assert!((w.w_axis.truncate() - Vec3::new(4.0, 5.0, 6.0)).length() < 1e-6);
    assert!((w.x_axis.truncate() - Quat::from_rotation_z(1.0) * Vec3::X).length() < 1e-6);
}

#[test]
fn a_material_edit_reaches_the_draw_and_pbr_fields() {
    let mut s = x3d_scene::parse_str(SCENE).unwrap();
    let p = handle(&s, "P");
    assert!(s.set_field(p, "baseColor", Value::Vec3(Vec3::new(0.0, 1.0, 0.5))).materials);
    assert!(s.set_field(p, "roughness", Value::Float(0.25)).materials);
    let d = &s.draws[0].material;
    assert_eq!(d.diffuse, Vec3::new(0.0, 1.0, 0.5));
    assert_eq!(d.pbr.unwrap().roughness, 0.25);
}

#[test]
fn an_unknown_field_or_node_changes_nothing() {
    let mut s = x3d_scene::parse_str(SCENE).unwrap();
    let before = s.nodes.len();
    assert!(!s.set_field(handle(&s, "M"), "nonsense", Value::Float(1.0)).any());
    assert!(!s.set_field(9999, "translation", Value::Vec3(Vec3::ONE)).any());
    assert_eq!(s.nodes.len(), before);
}
