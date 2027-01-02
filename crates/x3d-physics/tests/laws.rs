//! Bodies and joints against the laws of motion: each expected value is worked out by hand.
#![allow(clippy::unwrap_used)]

use glam::{Quat, Vec3};
use x3d_physics::Physics;
use x3d_scene::Scene;
use x3d_scene::physics::Motion;
use x3d_scene::runtime::{Local, Value};

fn collection(attributes: &str, content: &str, outside: &str) -> Scene {
    let xml = format!(
        r#"<X3D profile="Full" version="4.0"><Scene><RigidBodyCollection DEF="World" {attributes}>{content}</RigidBodyCollection>{outside}</Scene></X3D>"#
    );
    x3d_scene::parse_str(&xml).unwrap()
}

/// The only body, or the last one, `seconds` after load.
fn after(mut s: Scene, seconds: f64) -> Motion {
    let mut p = Physics::new(&s);
    p.step_to(&mut s, seconds);
    s.physics[0].bodies.last().unwrap().now
}

fn close(got: Vec3, want: Vec3, within: f32, what: &str) {
    assert!((got - want).length() < within, "{what}: got {got}, expected {want}");
}

const STILL: &str = r#"gravity="0 0 0""#;
const ROUND: &str = r#"inertia="0.5 0 0 0 0.5 0 0 0 0.5""#;

#[test]
fn a_body_without_a_collidable_falls() {
    let m = after(collection("", r#"<RigidBody linearVelocity="1 0 0"/>"#, ""), 1.0);
    close(m.linear_velocity, Vec3::new(1.0, -9.8, 0.0), 1e-3, "speed after 1 s");
    close(m.position, Vec3::new(1.0, -4.9, 0.0), 0.02, "1/2 g t^2");
}

#[test]
fn forces_add_up_and_divide_by_the_mass() {
    let body = format!(r#"<RigidBody mass="4" {ROUND} forces="2 0 0, 0 6 0"/>"#);
    let m = after(collection(STILL, &body, ""), 2.0);
    close(m.linear_velocity, Vec3::new(1.0, 3.0, 0.0), 1e-3, "F t / m");
    close(m.angular_velocity, Vec3::ZERO, 1e-6, "forces act at the centre of mass");
}

#[test]
fn a_torque_turns_a_body_by_its_inertia() {
    let m = after(collection(STILL, r#"<RigidBody torques="0 3 0" inertia="1 0 0 0 1.5 0 0 0 2"/>"#, ""), 1.0);
    close(m.angular_velocity, Vec3::new(0.0, 2.0, 0.0), 1e-3, "T t / I");
}

#[test]
fn the_default_inertia_comes_from_the_density_model_then_from_the_collidables() {
    let spin = |content: &str| {
        let body = format!(r#"<RigidBody mass="6" torques="0 0 1">{content}</RigidBody>"#);
        after(collection(STILL, &body, ""), 1.0).angular_velocity.z
    };
    // A solid box: m (x^2 + y^2) / 12 = 6 * 5 / 12 = 2.5.
    let model = spin(r#"<Box containerField="massDensityModel" size="1 2 3"/>"#);
    assert!((model - 0.4).abs() < 1e-3, "{model}");
    let shape = r#"<CollidableShape containerField="geometry"><Shape><Box size="1 2 3"/></Shape></CollidableShape>"#;
    assert!((spin(shape) - 0.4).abs() < 1e-3);
    // Two 1 m cubes with centres 2 m apart, as one body: 2 * (3/6 + 3 * 1^2) = 7.
    let pair = r#"<CollidableShape containerField="geometry" translation="1 0 0"><Shape><Box size="1 1 1"/></Shape></CollidableShape>
        <CollidableShape containerField="geometry" translation="-1 0 0"><Shape><Box size="1 1 1"/></Shape></CollidableShape>"#;
    assert!((spin(pair) - 1.0 / 7.0).abs() < 1e-3);
}

#[test]
fn a_lopsided_body_tumbles_and_keeps_its_angular_momentum_and_energy() {
    let inertia = Vec3::new(0.1, 0.2, 0.3);
    let body = r#"<RigidBody inertia="0.1 0 0 0 0.2 0 0 0 0.3" angularVelocity="0.05 4 0.05"/>"#;
    let mut s = collection(STILL, body, "");
    let state = |m: Motion| {
        let w = m.orientation.inverse() * m.angular_velocity;
        (m.orientation * (inertia * w), 0.5 * w.dot(inertia * w), w)
    };
    let (momentum, energy, _) = state(s.physics[0].bodies[0].now);
    let mut p = Physics::new(&s);
    let mut flipped = false;
    for k in 1..=600 {
        p.step_to(&mut s, f64::from(k) / 60.0);
        let (l, e, w) = state(s.physics[0].bodies[0].now);
        flipped |= w.y < -3.0;
        assert!((l - momentum).length() < 0.02 * momentum.length(), "momentum at step {k}: {l}");
        assert!((e - energy).abs() < 0.01 * energy, "energy at step {k}: {e}");
    }
    assert!(flipped, "a spin about the middle axis turns over (the tennis racket effect)");
}

#[test]
fn damping_slows_a_body_exponentially() {
    let body = format!(
        r#"<RigidBody mass="2" {ROUND} linearVelocity="3 0 0" angularVelocity="0 2 0" autoDamp="true"
            linearDampingFactor="1" angularDampingFactor="0.25"/>"#
    );
    let m = after(collection(STILL, &body, ""), 2.0);
    let left = (-1.0f32).exp();
    close(m.linear_velocity, Vec3::X * 3.0 * left, 5e-3, "v e^(-c t / m)");
    close(m.angular_velocity, Vec3::Y * 2.0 * left, 5e-3, "w e^(-c t / I)");
}

#[test]
fn a_free_body_turns_about_its_centre_of_mass() {
    // The centre is at (0.5, 0, 0) and still; the origin goes round it.
    let turn = std::f64::consts::PI / 2.0;
    let m = after(
        collection(STILL, &format!(r#"<RigidBody {ROUND} centerOfMass="0.5 0 0" angularVelocity="0 0 1"/>"#), ""),
        turn,
    );
    close(m.position, Vec3::new(0.5, -0.5, 0.0), 0.01, "a quarter turn round the centre");
}

#[test]
fn a_hinge_on_a_turned_body_keeps_its_axis() {
    // The body is authored turned about Y; its hinge axis is still the collection's Z.
    let body = r#"<RigidBody DEF="Bob" position="1 0 0" orientation="0 1 0 1.2" inertia="0.01 0 0 0 0.01 0 0 0 0.01"/>
        <SingleAxisHingeJoint axis="0 0 1"><RigidBody USE="Bob" containerField="body2"/></SingleAxisHingeJoint>"#;
    let mut s = collection("", body, "");
    let mut p = Physics::new(&s);
    for k in 1..=120 {
        p.step_to(&mut s, f64::from(k) / 60.0);
        let m = s.physics[0].bodies[0].now;
        assert!(m.position.z.abs() < 1e-3, "stays in its plane: {}", m.position);
        // The joint does no work, so what the body falls by it has as speed (radius of gyration 0.1).
        let energy = 0.5 * 1.01 * m.linear_velocity.length_squared() + 9.8 * m.position.y;
        assert!(energy.abs() < 0.02 * 9.8, "step {k}: {energy} J of the 9.8 J swing");
    }
}

const HINGE: &str = r#"<RigidBody DEF="Door" inertia="0.5 0 0 0 0.5 0 0 0 0.5" angularVelocity="0 2 0"/>
    <SingleAxisHingeJoint DEF="J" axis="0 1 0" forceOutput='"angle" "angleRate"' ATTRIBUTES><RigidBody USE="Door" containerField="body2"/></SingleAxisHingeJoint>"#;

#[test]
fn a_joint_sends_the_outputs_it_is_asked_for_past_a_whole_turn() {
    let dial = r#"<ScalarInterpolator DEF="Dial" key="0 100" keyValue="0 100"/><Transform DEF="T"/>
        <PositionInterpolator DEF="Move" key="0 100" keyValue="0 0 0 100 0 0"/>
        <ROUTE fromNode="J" fromField="angle" toNode="Move" toField="set_fraction"/>
        <ROUTE fromNode="Move" fromField="value_changed" toNode="T" toField="set_translation"/>"#;
    let mut s = collection(STILL, &HINGE.replace("ATTRIBUTES", ""), dial);
    let mut p = Physics::new(&s);
    p.step_to(&mut s, 5.0);
    let readings = &s.physics[0].joints[0].readings;
    assert_eq!(readings.iter().map(|r| r.0).collect::<Vec<_>>(), ["angle", "angleRate"]);
    let Value::Float(angle) = readings[0].1 else { panic!("{readings:?}") };
    assert!((angle - 10.0).abs() < 0.01, "2 rad/s for 5 s, more than a turn: {angle}");
    let moved = s.nodes.iter().any(|n| matches!(n.local, Local::Trs(t) if (t.translation.x - angle).abs() < 1e-3));
    assert!(moved, "the ROUTE carried the angle");
}

#[test]
fn a_stop_holds_or_bounces() {
    let rate = |bounce: &str| {
        let attributes = format!(r#"minAngle="-1" maxAngle="1" stopBounce="{bounce}""#);
        let m = after(collection(STILL, &HINGE.replace("ATTRIBUTES", &attributes), ""), 0.8);
        (m.angular_velocity.y, 2.0 * m.orientation.y.asin())
    };
    let (held, angle) = rate("0");
    assert!(held.abs() < 1e-3 && (angle - 1.0).abs() < 0.01, "rests at the stop: {held}, {angle}");
    let (back, _) = rate("0.5");
    assert!((back + 1.0).abs() < 0.02, "comes back at half the speed: {back}");
}

#[test]
fn a_motor_reaches_its_speed_at_the_rate_its_torque_allows() {
    let xml = r#"<RigidBody DEF="Wheel" inertia="0.5 0 0 0 0.5 0 0 0 0.5"/>
        <DoubleAxisHingeJoint axis1="0 1 0" axis2="1 0 0" desiredAngularVelocity2="3" maxTorque2="1.5">
        <RigidBody USE="Wheel" containerField="body2"/></DoubleAxisHingeJoint>"#;
    let speed = |t| after(collection(STILL, xml, ""), t).angular_velocity.x;
    assert!((speed(0.5) - 1.5).abs() < 0.03, "1.5 N m on 0.5 kg m^2 for half a second: {}", speed(0.5));
    assert!((speed(2.0) - 3.0).abs() < 0.01, "then its speed: {}", speed(2.0));
}

#[test]
fn events_steer_a_running_body() {
    // A TimeSensor-free way in: the scene's own event interface.
    let xml = format!(r#"<RigidBody DEF="Ship" {ROUND}/>"#);
    let out = r#"<Transform DEF="Seen"/><ROUTE fromNode="Ship" fromField="position_changed" toNode="Seen" toField="set_translation"/>"#;
    let mut s = collection(STILL, &xml, out);
    let mut p = Physics::new(&s);
    let push = s.animation.pool.list(x3d_scene::runtime::List::Vec3(vec![Vec3::X * 2.0]));
    s.step_traced(0.0, &[("Ship".into(), "set_forces".into(), push)], None);
    p.step_to(&mut s, 1.0);
    let m = s.physics[0].bodies[0].now;
    close(m.linear_velocity, Vec3::X * 2.0, 1e-3, "pushed for a second");
    s.step_traced(1.0, &[("Ship".into(), "set_orientation".into(), Value::Rotation(Quat::from_rotation_y(1.0)))], None);
    p.step_to(&mut s, 1.5);
    let m = s.physics[0].bodies[0].now;
    assert!(m.orientation.angle_between(Quat::from_rotation_y(1.0)) < 1e-3, "turned by an event");
    p.step_to(&mut s, 0.0);
    assert_eq!(s.physics[0].bodies[0].now.position, Vec3::ZERO, "time 0 is as authored");
}

#[test]
fn the_mujoco_model_hangs_joined_bodies_in_a_tree() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/scenes/arm.x3d");
    let model = x3d_physics::mjcf(&x3d_scene::load(&path).unwrap().physics[0]);
    let doc = model.replace('\n', " ");
    let at = |what: &str| doc.find(what).unwrap_or_else(|| panic!("no {what} in {model}"));
    assert!(at("<body name=\"Base\"") < at("<body name=\"Turret\"") && at("name=\"Turret\"") < at("name=\"Boom\""));
    assert_eq!(doc.matches("type=\"hinge\"").count(), 2);
    assert_eq!(doc.matches("type=\"ball\"").count(), 1);
    assert_eq!(doc.matches("<freejoint/>").count(), 0);
}
