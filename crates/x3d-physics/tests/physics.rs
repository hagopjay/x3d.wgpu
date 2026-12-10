//! X3D RigidBodyCollections, simulated: things fall, land, follow ROUTEs and hang from joints.
#![allow(clippy::unwrap_used)]

use glam::Vec3;
use x3d_physics::Physics;
use x3d_scene::runtime::Local;

const DROP: &str = r#"<X3D profile="Full" version="4.0"><Scene>
  <Transform DEF="Marker"><Shape><Box size="0.1 0.1 0.1"/></Shape></Transform>
  <RigidBodyCollection DEF="World" gravity="0 -9.8 0">
    <RigidBody DEF="Floor" fixed="true" position="0 -0.5 0">
      <CollidableShape containerField="geometry"><Shape><Box size="20 1 20"/></Shape></CollidableShape>
    </RigidBody>
    <RigidBody DEF="Crate" mass="2" position="0 3 0">
      <CollidableShape containerField="geometry"><Shape><Appearance><Material/></Appearance><Box size="1 1 1"/></Shape></CollidableShape>
    </RigidBody>
    <RigidBody DEF="Ball" mass="1" position="3 5 0" linearVelocity="0 0 0">
      <CollidableShape containerField="geometry"><Shape><Sphere radius="0.5"/></Shape></CollidableShape>
    </RigidBody>
  </RigidBodyCollection>
  <ROUTE fromNode="Crate" fromField="position_changed" toNode="Marker" toField="set_translation"/>
</Scene></X3D>"#;

#[test]
fn bodies_load_with_their_collidables_drawn() {
    let s = x3d_scene::parse_str(DROP).unwrap();
    assert_eq!(s.physics.len(), 1);
    assert_eq!(s.physics[0].bodies.len(), 3);
    assert_eq!(s.draws.len(), 4, "marker + three collidable shapes");
    let r = s.report.to_string();
    assert!(!r.contains("RigidBody") && !r.contains("Collidable"), "{r}");
    assert!(s.physics[0].bodies[1].anim.is_some(), "the routed body is an event source");
}

#[test]
fn a_crate_falls_and_lands_on_the_floor_and_drives_its_route() {
    let mut s = x3d_scene::parse_str(DROP).unwrap();
    let mut p = Physics::new(&s);
    assert_eq!(p.body_count(), 3);
    p.step_to(&mut s, 0.5);
    let mid = p.body_position(&s, "Crate").unwrap();
    assert!(mid.y < 3.0 && mid.y > 0.5, "falling: {mid}");
    p.step_to(&mut s, 4.0);
    let crate_ = p.body_position(&s, "Crate").unwrap();
    assert!((crate_.y - 0.5).abs() < 0.05, "resting on the floor: {crate_}");
    let ball = p.body_position(&s, "Ball").unwrap();
    assert!((ball.y - 0.5).abs() < 0.05, "ball resting: {ball}");
    assert_eq!(p.body_position(&s, "Floor").unwrap(), Vec3::new(0.0, -0.5, 0.0), "fixed stays put");
    // The crate's draw follows its body…
    let node = s.physics[0].bodies[1].node as usize;
    assert!((s.nodes[node].world.w_axis.y - crate_.y).abs() < 1e-5);
    // …and the ROUTE moved the marker Transform to the same place.
    let marker = s.draws[0].node as usize;
    let Local::Trs(t) = s.nodes[marker].local else { panic!("marker is a Transform") };
    assert!((t.translation - crate_).length() < 1e-4, "{} vs {crate_}", t.translation);
}

#[test]
fn the_same_time_gives_the_same_state() {
    let run = |steps: &[f64]| {
        let mut s = x3d_scene::parse_str(DROP).unwrap();
        let mut p = Physics::new(&s);
        for &t in steps {
            p.step_to(&mut s, t);
        }
        p.body_position(&s, "Ball").unwrap()
    };
    assert_eq!(run(&[2.0]), run(&[0.3, 1.1, 2.0]));
    assert_eq!(run(&[3.0, 2.0]), run(&[2.0]), "going back rebuilds and replays");
}

#[test]
fn a_hinged_pendulum_swings_about_its_anchor() {
    let xml = r#"<X3D><Scene><RigidBodyCollection>
      <RigidBody DEF="Bob" mass="1" position="1 0 0">
        <CollidableShape containerField="geometry"><Shape><Sphere radius="0.1"/></Shape></CollidableShape>
      </RigidBody>
      <SingleAxisHingeJoint anchorPoint="0 0 0" axis="0 0 1"><RigidBody USE="Bob" containerField="body2"/></SingleAxisHingeJoint>
    </RigidBodyCollection></Scene></X3D>"#;
    let mut s = x3d_scene::parse_str(xml).unwrap();
    assert_eq!(s.physics[0].joints.len(), 1);
    let mut p = Physics::new(&s);
    for i in 1..=60 {
        p.step_to(&mut s, f64::from(i) * 0.05);
        let b = p.body_position(&s, "Bob").unwrap();
        assert!((b.length() - 1.0).abs() < 0.03, "stays 1 m from the hinge: {b}");
        assert!(b.z.abs() < 1e-3, "stays in the hinge plane: {b}");
    }
    let b = p.body_position(&s, "Bob").unwrap();
    assert!(b.y < -0.05 || b.x < 0.99, "it swung: {b}");
}
