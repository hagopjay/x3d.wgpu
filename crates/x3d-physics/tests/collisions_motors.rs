//! CollisionCollection, CollisionSpace, CollisionSensor (contacts and isActive) and MotorJoint.
#![allow(clippy::unwrap_used)]

use x3d_physics::Physics;
use x3d_scene::runtime::Local;

/// A floor, a crate dropped on it and a ball dropped beside it; the collider holds the floor and
/// the crate (the ball's collidable is left out, so it falls through), with `bounce`.
fn drop_scene(sensor_enabled: bool, bounce: f32) -> String {
    format!(
        r#"<X3D profile="Full" version="4.1"><Scene>
  <Transform DEF="Lamp"><DirectionalLight DEF="Light" on="false"/></Transform>
  <RigidBodyCollection DEF="World">
    <RigidBody DEF="Floor" fixed="true" position="0 -0.5 0">
      <CollidableShape DEF="FloorShape" containerField="geometry"><Shape><Box size="20 1 20"/></Shape></CollidableShape>
    </RigidBody>
    <RigidBody DEF="Crate" position="0 2 0">
      <CollidableOffset DEF="CrateOffset" containerField="geometry" translation="0 0 0">
        <CollidableShape DEF="CrateShape"><Shape><Box size="1 1 1"/></Shape></CollidableShape>
      </CollidableOffset>
    </RigidBody>
    <RigidBody DEF="Ball" position="3 2 0">
      <CollidableShape DEF="BallShape" containerField="geometry"><Shape><Sphere radius="0.5"/></Shape></CollidableShape>
    </RigidBody>
    <CollisionCollection DEF="Coll" containerField="collider" bounce="{bounce}">
      <CollidableShape USE="FloorShape"/>
      <CollisionSpace><CollidableOffset USE="CrateOffset"/></CollisionSpace>
    </CollisionCollection>
  </RigidBodyCollection>
  <CollisionSensor DEF="Sensor" enabled="{sensor_enabled}"><CollisionCollection USE="Coll"/></CollisionSensor>
  <ROUTE fromNode="Sensor" fromField="isActive" toNode="Light" toField="set_on"/>
</Scene></X3D>"#
    )
}

fn light_on(s: &x3d_scene::Scene) -> bool {
    s.lights[0].on
}

#[test]
fn the_collider_picks_who_touches_and_the_sensor_reports_contacts() {
    let mut s = x3d_scene::parse_str(&drop_scene(true, 0.0)).unwrap();
    let r = s.report.to_string();
    assert!(!r.contains("Collision"), "{r}");
    let filter = s.physics[0].collider.as_ref().unwrap();
    assert_eq!(filter.members.len(), 2, "the floor and the crate (through its CollisionSpace)");
    assert_eq!(s.collision_sensors[0].collection, Some(0));
    assert!(s.collision_sensors[0].anim.is_some());

    let mut p = Physics::new(&s);
    p.step_to(&mut s, 0.2);
    assert!(p.contacts(0).is_empty() && !p.sensor_active(0), "nothing touches in the air");
    assert!(!light_on(&s));
    p.step_to(&mut s, 2.0);
    let crate_ = p.body_position(&s, "Crate").unwrap();
    assert!((crate_.y - 0.5).abs() < 0.05, "the crate rests on the floor: {crate_}");
    let ball = p.body_position(&s, "Ball").unwrap();
    assert!(ball.y < -1.0, "the ball is not in the collider and falls through: {ball}");

    let contacts = p.contacts(0);
    assert!(!contacts.is_empty(), "the crate touches the floor");
    for c in contacts {
        assert!(c.position.y.abs() < 0.05, "on the floor's top: {:?}", c.position);
        assert!(c.normal.y.abs() > 0.99, "normal along y: {:?}", c.normal);
        let bodies = [c.body1, c.body2];
        assert!(bodies.contains(&0) && bodies.contains(&1), "floor and crate: {bodies:?}");
    }
    assert!(p.sensor_active(0));
    assert!(light_on(&s), "isActive went along the ROUTE");
}

#[test]
fn a_disabled_sensor_reports_nothing() {
    let mut s = x3d_scene::parse_str(&drop_scene(false, 0.0)).unwrap();
    let mut p = Physics::new(&s);
    p.step_to(&mut s, 2.0);
    assert!(p.contacts(0).is_empty() && !p.sensor_active(0));
    assert!(!light_on(&s));
}

#[test]
fn bounce_comes_from_the_collision_collection() {
    let peak_after_landing = |bounce: f32| {
        let mut s = x3d_scene::parse_str(&drop_scene(true, bounce)).unwrap();
        let mut p = Physics::new(&s);
        let mut landed = false;
        let mut peak = f32::MIN;
        for k in 1..=120 {
            p.step_to(&mut s, f64::from(k) / 60.0);
            let y = p.body_position(&s, "Crate").unwrap().y;
            landed |= y < 0.6;
            if landed {
                peak = peak.max(y);
            }
        }
        peak
    };
    let (dead, bouncy) = (peak_after_landing(0.0), peak_after_landing(0.9));
    assert!(dead < 0.6, "no bounce: {dead}");
    assert!(bouncy > 0.9, "bounce 0.9 springs back up: {bouncy}");
}

const MOTOR: &str = r#"<X3D profile="Full" version="4.1"><Scene>
  <RigidBodyCollection gravity="0 0 0">
    <RigidBody DEF="Base" fixed="true">
      <CollidableShape containerField="geometry"><Shape><Box size="0.2 0.2 0.2"/></Shape></CollidableShape>
    </RigidBody>
    <RigidBody DEF="Wheel" position="0 0 2">
      <CollidableShape containerField="geometry"><Shape><Cylinder radius="0.5" height="0.1"/></Shape></CollidableShape>
    </RigidBody>
    <MotorJoint enabledAxes="1" motor1Axis="0 1 0" axis1Torque="TORQUE" axis1Angle="ANGLE" autoCalc="AUTO">
      <RigidBody USE="Base" containerField="body1"/><RigidBody USE="Wheel" containerField="body2"/>
    </MotorJoint>
    <CollisionCollection containerField="collider"/>
  </RigidBodyCollection>
</Scene></X3D>"#;

fn wheel_turn(xml: &str, t: f64) -> (f32, glam::Vec3) {
    let mut s = x3d_scene::parse_str(xml).unwrap();
    let mut p = Physics::new(&s);
    p.step_to(&mut s, t);
    let node = s.physics[0].bodies[1].node as usize;
    let Local::Trs(trs) = s.nodes[node].local else { panic!("a body pose") };
    let (axis, angle) = trs.rotation.to_axis_angle();
    (angle * axis.y.signum(), trs.translation)
}

#[test]
fn a_motor_joint_with_auto_calc_turns_body2_with_its_torque() {
    let xml = MOTOR.replace("TORQUE", "2").replace("ANGLE", "0").replace("AUTO", "true");
    let (angle, at) = wheel_turn(&xml, 0.5);
    assert!(angle > 0.2, "turned about +Y: {angle}");
    assert!((at - glam::Vec3::new(0.0, 0.0, 2.0)).length() < 1e-3, "the motor holds nothing in place: {at}");
}

#[test]
fn a_motor_joint_without_auto_calc_holds_its_angle() {
    let xml = MOTOR.replace("TORQUE", "0").replace("ANGLE", "0.8").replace("AUTO", "false");
    let (angle, _) = wheel_turn(&xml, 2.0);
    assert!((angle - 0.8).abs() < 0.05, "settles at axis1Angle: {angle}");
}

#[test]
fn the_demo_scene_lights_up_when_the_crate_lands_and_the_spinner_turns() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes/48_collision_motor.x3d");
    let mut s = x3d_scene::load(&path).unwrap();
    assert!(!s.report.to_string().contains("unsupported"), "{}", s.report);
    let lamp = s.lights.iter().position(|l| !l.on).unwrap();
    let mut p = Physics::new(&s);
    p.step_to(&mut s, 0.3);
    assert!(!s.lights[lamp].on, "the spinner rests on its hub: {:?}", p.contacts(0).len());
    p.step_to(&mut s, 3.0);
    assert!(s.lights[lamp].on, "isActive lit the lamp");
    let ball = p.body_position(&s, "Ball").unwrap();
    assert!(ball.y < -1.0, "the ball falls through: {ball}");
    let spinner = s.physics[0].bodies[4].node as usize;
    let Local::Trs(t) = s.nodes[spinner].local else { panic!() };
    assert!(t.rotation.to_axis_angle().1 > 0.5, "the motor turned the spinner");
}
