//! The event model against the text of ISO/IEC 19775-1 (X3D 4.1), clause by clause.
//!
//! Each test names the rule it checks. They came out of the December 2026 audit, which found that the
//! cascade accepted these ROUTEs but dropped the events without a word. (Only DEFs that some ROUTE
//! names join the event graph, so each scene routes the node it pokes somewhere.)

use glam::Vec3;
use x3d_scene::runtime::{List, Value};
use x3d_scene::{Scene, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

fn sent<'a>(ev: &'a [(String, String, Value)], def: &str, field: &str) -> Vec<&'a Value> {
    ev.iter().filter(|(d, f, _)| d == def && f == field).map(|e| &e.2).collect()
}

/// 4.4.2.2: an inputOutput field that takes an event sends it on as `_changed`, so ROUTEs chain through
/// Transforms (and Materials, Switches…).
#[test]
fn a_transform_sends_translation_changed_on() {
    let mut s = scene(
        "<Transform DEF='A'><Shape><Box/></Shape></Transform>
         <Transform DEF='B'><Shape><Sphere/></Shape></Transform>
         <TimeSensor DEF='T' cycleInterval='2' loop='true'/>
         <PositionInterpolator DEF='P' key='0 1' keyValue='0 0 0, 4 0 0'/>
         <ROUTE fromNode='T' fromField='fraction_changed' toNode='P' toField='set_fraction'/>
         <ROUTE fromNode='P' fromField='value_changed' toNode='A' toField='set_translation'/>
         <ROUTE fromNode='A' fromField='translation_changed' toNode='B' toField='set_translation'/>",
    );
    s.advance(1.0);
    let a = s.draws[0].transform.transform_point3(Vec3::ZERO);
    let b = s.draws[1].transform.transform_point3(Vec3::ZERO);
    assert!(a.distance(Vec3::new(2.0, 0.0, 0.0)) < 1e-3, "{a}");
    assert!(b.distance(a) < 1e-3, "B did not follow A: {b}");
}

/// 4.4.2.2 for a behaviour node: TimeSensor.enabled is inputOutput.
#[test]
fn a_time_sensor_sends_enabled_changed() {
    let mut s = scene(
        "<TimeSensor DEF='T' cycleInterval='10' enabled='false'/><BooleanToggle DEF='B'/>
         <ROUTE fromNode='T' fromField='enabled_changed' toNode='B' toField='set_boolean'/>",
    );
    let ev = s.inject("T", "set_enabled", Value::Bool(true), 0.0);
    assert_eq!(sent(&ev, "B", "toggle"), [&Value::Bool(true)], "{ev:?}");
}

/// 7.2.2: set_bind TRUE binds a Viewpoint (isBound TRUE, bindTime) and unbinds the old top (isBound FALSE);
/// set_bind FALSE on the top binds the one below again.
#[test]
fn set_bind_moves_the_viewpoint_stack() {
    let mut s = scene(
        "<Viewpoint DEF='V1' position='0 0 10'/><Viewpoint DEF='V2' position='0 0 50'/>
         <BooleanFilter DEF='F'/>
         <ROUTE fromNode='F' fromField='inputTrue' toNode='V2' toField='set_bind'/>
         <ROUTE fromNode='F' fromField='inputFalse' toNode='V2' toField='set_bind'/>
         <BooleanToggle DEF='Sink'/>
         <ROUTE fromNode='V1' fromField='isBound' toNode='Sink' toField='set_boolean'/>",
    );
    // The first frame announces the Viewpoint bound at load.
    let ev = s.inject("F", "nothing", Value::Bool(true), 0.0);
    assert_eq!(sent(&ev, "V1", "isBound"), [&Value::Bool(true)], "{ev:?}");
    assert_eq!(s.bound_viewpoint(), 0);

    let ev = s.inject("V2", "set_bind", Value::Bool(true), 0.5);
    assert_eq!(sent(&ev, "V1", "isBound"), [&Value::Bool(false)], "{ev:?}");
    assert_eq!(sent(&ev, "V2", "isBound"), [&Value::Bool(true)], "{ev:?}");
    assert_eq!(sent(&ev, "V2", "bindTime").len(), 1, "{ev:?}");
    assert_eq!(s.bound_viewpoint(), 1);

    // Binding it again changes nothing.
    let ev = s.inject("V2", "set_bind", Value::Bool(true), 0.6);
    assert!(sent(&ev, "V2", "isBound").is_empty(), "{ev:?}");

    let ev = s.inject("V2", "set_bind", Value::Bool(false), 0.7);
    assert_eq!(sent(&ev, "V2", "isBound"), [&Value::Bool(false)], "{ev:?}");
    assert_eq!(sent(&ev, "V1", "isBound"), [&Value::Bool(true)], "{ev:?}");
    assert_eq!(s.bound_viewpoint(), 0);
}

/// The viewer learns which Viewpoint events bound, so it can move the camera there.
#[test]
fn changes_name_the_viewpoint_events_bound() {
    let mut s = scene(
        "<Viewpoint DEF='V1'/><Viewpoint DEF='V2' position='0 0 50'/>
         <TimeSensor DEF='T' cycleInterval='1' startTime='1000000000.5'/>
         <BooleanFilter DEF='F'/>
         <ROUTE fromNode='T' fromField='isActive' toNode='F' toField='set_boolean'/>
         <ROUTE fromNode='F' fromField='inputTrue' toNode='V2' toField='set_bind'/>",
    );
    assert_eq!(s.advance(0.1).viewpoint, None);
    assert_eq!(s.advance(0.6).viewpoint, Some(1));
    assert_eq!(s.advance(0.7).viewpoint, None);
}

/// 8.4.1: cycleTime goes out when the sensor starts and at the start of every later cycle.
#[test]
fn a_time_sensor_sends_cycle_time() {
    let mut s = scene(
        "<TimeSensor DEF='T' cycleInterval='1' loop='true'/>
         <TimeTrigger DEF='X'/><ROUTE fromNode='T' fromField='cycleTime' toNode='X' toField='set_boolean'/>",
    );
    let first = s.inject("X", "nothing", Value::Bool(true), 0.0);
    let same_cycle = s.inject("X", "nothing", Value::Bool(true), 0.5);
    let next_cycle = s.inject("X", "nothing", Value::Bool(true), 1.25);
    assert_eq!(sent(&first, "T", "cycleTime").len(), 1, "{first:?}");
    assert!(sent(&same_cycle, "T", "cycleTime").is_empty(), "{same_cycle:?}");
    assert_eq!(sent(&next_cycle, "T", "cycleTime").len(), 1, "{next_cycle:?}");
}

/// 8.2.4: pauseTime pauses an active sensor (isPaused TRUE, no fraction events), resumeTime resumes it,
/// and elapsedTime leaves the paused time out.
#[test]
fn pause_and_resume() {
    const T0: f64 = x3d_scene::runtime::LOAD_TIME;
    let mut s = scene(
        "<TimeSensor DEF='T' cycleInterval='10' loop='true'/><TimeTrigger DEF='Sink'/><ROUTE fromNode='T' fromField='isActive' toNode='Sink' toField='set_boolean'/>",
    );
    s.inject("T", "nothing", Value::Bool(true), 0.0);
    s.inject("T", "set_pauseTime", Value::Time(T0 + 2.0), 1.0);
    let ev = s.inject("T", "nothing", Value::Bool(true), 2.5);
    assert_eq!(sent(&ev, "T", "isPaused"), [&Value::Bool(true)], "{ev:?}");
    assert!(sent(&ev, "T", "fraction").is_empty(), "{ev:?}");
    let ev = s.inject("T", "nothing", Value::Bool(true), 4.0);
    assert!(sent(&ev, "T", "fraction").is_empty(), "paused: {ev:?}");
    s.inject("T", "set_resumeTime", Value::Time(T0 + 5.0), 4.5);
    let ev = s.inject("T", "nothing", Value::Bool(true), 6.0);
    assert_eq!(sent(&ev, "T", "isPaused"), [&Value::Bool(false)], "{ev:?}");
    // 8.2.4.4: the clock stops at the tick that sees pauseTime (2.5) and starts again at the one
    // that sees resumeTime (6): active for 6 s, paused for 3.5, so 2.5 s elapsed.
    assert_eq!(sent(&ev, "T", "elapsedTime"), [&Value::Time(2.5)], "{ev:?}");
    assert_eq!(sent(&ev, "T", "fraction"), [&Value::Float(0.25)], "{ev:?}");
    assert_eq!(sent(&ev, "T", "resumeTime"), [&Value::Time(T0 + 6.0)], "{ev:?}");
}

/// 8.4.1: a one-shot cycle that stopTime cut short ends with the fraction at stopTime (0.5),
/// not with fraction 1.
#[test]
fn a_cycle_cut_short_by_stop_time_does_not_finish() {
    const T0: f64 = x3d_scene::runtime::LOAD_TIME;
    let mut s = scene(&format!(
        "<TimeSensor DEF='T' cycleInterval='1' startTime='{}' stopTime='{}'/><TimeTrigger DEF='Sink'/><ROUTE fromNode='T' fromField='isActive' toNode='Sink' toField='set_boolean'/>",
        T0 + 1.0,
        T0 + 1.5
    ));
    s.inject("T", "nothing", Value::Bool(true), 1.2);
    let ev = s.inject("T", "nothing", Value::Bool(true), 3.0);
    assert_eq!(sent(&ev, "T", "fraction"), [&Value::Float(0.5)], "{ev:?}");
    assert_eq!(sent(&ev, "T", "time"), [&Value::Time(T0 + 1.5)], "{ev:?}");
    assert_eq!(sent(&ev, "T", "isActive"), [&Value::Bool(false)], "{ev:?}");
    let ev = s.inject("T", "nothing", Value::Bool(true), 4.0);
    assert!(sent(&ev, "T", "fraction").is_empty(), "{ev:?}");
}

/// 8.2.4.3: the last fraction of a one-shot run is 1, also when the times round badly. An f64 near 1e9 s has
/// steps of 1e-7 s, so the end of a .73 s cycle can read as a hair past it, which is a hair past 0.
#[test]
fn a_one_shot_run_ends_at_exactly_one() {
    const T0: f64 = x3d_scene::runtime::LOAD_TIME;
    for i in 0..40 {
        let start = 0.35 + f64::from(i) * 0.0137;
        let mut s = scene(&format!(
            "<TimeSensor DEF='T' cycleInterval='.73' startTime='{}'/><TimeTrigger DEF='Sink'/><ROUTE fromNode='T' fromField='isActive' toNode='Sink' toField='set_boolean'/>",
            T0 + start
        ));
        s.inject("T", "nothing", Value::Bool(true), start + 0.1);
        let ev = s.inject("T", "nothing", Value::Bool(true), start + 0.9);
        assert_eq!(sent(&ev, "T", "fraction"), [&Value::Float(1.0)], "start {start}: {ev:?}");
    }
}

/// 8.4.1: a new cycleInterval changes the speed of a running clock and keeps its place in the cycle.
#[test]
fn a_new_cycle_interval_keeps_the_place() {
    let mut s = scene(
        "<TimeSensor DEF='T' cycleInterval='2' loop='true'/><TimeTrigger DEF='Sink'/><ROUTE fromNode='T' fromField='isActive' toNode='Sink' toField='set_boolean'/>",
    );
    s.inject("T", "nothing", Value::Bool(true), 0.0);
    s.inject("T", "set_cycleInterval", Value::Time(4.0), 1.0);
    for (t, want) in [(2.0, 0.75), (2.8, 0.95), (4.0, 0.25)] {
        let ev = s.inject("T", "nothing", Value::Bool(true), t);
        let [Value::Float(f)] = sent(&ev, "T", "fraction")[..] else { panic!("one fraction: {ev:?}") };
        assert!((f - want).abs() < 1e-6, "t = {t}: {f}, not {want}");
    }
}

/// 19.3.1: key and keyValue are inputOutput; a new table takes effect at once.
#[test]
fn set_key_value_replaces_the_table() {
    let mut s = scene(
        "<ScalarInterpolator DEF='S' key='0 1' keyValue='0 1'/><ScalarInterpolator DEF='Sink'/>
         <ROUTE fromNode='S' fromField='value_changed' toNode='Sink' toField='set_fraction'/>",
    );
    let table = s.animation.pool.list(List::Float(vec![10.0, 20.0]));
    let ev = s.inject("S", "set_keyValue", table, 0.0);
    assert_eq!(sent(&ev, "S", "keyValue").len(), 1, "keyValue_changed: {ev:?}");
    let ev = s.inject("S", "set_fraction", Value::Float(0.5), 0.1);
    assert_eq!(sent(&ev, "S", "value"), [&Value::Float(15.0)], "{ev:?}");
}

/// 30.4.2: BooleanToggle.toggle is inputOutput; set_toggle sets the state.
#[test]
fn set_toggle_sets_the_state() {
    let mut s = scene(
        "<BooleanToggle DEF='B'/><BooleanToggle DEF='Sink'/>
         <ROUTE fromNode='B' fromField='toggle' toNode='Sink' toField='set_boolean'/>",
    );
    s.inject("B", "set_toggle", Value::Bool(true), 0.0);
    let ev = s.inject("B", "set_boolean", Value::Bool(true), 0.1);
    assert_eq!(sent(&ev, "B", "toggle"), [&Value::Bool(false)], "{ev:?}");
}

/// 4.4.8.3: loops are broken by sending each ROUTE at most once per timestamp, also now that Transforms
/// send their fields on.
#[test]
fn a_loop_through_two_transforms_ends() {
    let mut s = scene(
        "<Transform DEF='A'><Shape><Box/></Shape></Transform><Transform DEF='B'><Shape><Box/></Shape></Transform>
         <ROUTE fromNode='A' fromField='translation_changed' toNode='B' toField='set_translation'/>
         <ROUTE fromNode='B' fromField='translation_changed' toNode='A' toField='set_translation'/>",
    );
    let ev = s.inject("A", "set_translation", Value::Vec3(Vec3::X), 0.0);
    assert_eq!(sent(&ev, "B", "translation").len(), 1, "{ev:?}");
    assert!(sent(&ev, "A", "translation").len() <= 2, "{ev:?}");
}

/// 29.2.5 (and 19777-1): eventsProcessed runs once a timestamp, after every event of it reached the
/// Script, and what it sends joins the same cascade.
#[cfg(feature = "ecmascript")]
#[test]
fn events_processed_runs_once_per_timestamp() {
    use x3d_scene::ecmascript::JsHost;
    let mut s = scene(
        r#"<TimeSensor DEF="T" cycleInterval="4" loop="true"/>
        <Transform DEF="Out"><Shape><Box/></Shape></Transform>
        <Script DEF="S">
          <field name="set_a" type="SFFloat" accessType="inputOnly"/>
          <field name="set_b" type="SFTime" accessType="inputOnly"/>
          <field name="calls" type="SFInt32" accessType="initializeOnly" value="0"/>
          <field name="got" type="SFInt32" accessType="initializeOnly" value="0"/>
          <field name="out" type="SFVec3f" accessType="outputOnly"/>
          <![CDATA[ecmascript:
            function set_a(v) { got++; }
            function set_b(v) { got++; }
            function eventsProcessed() { calls++; out = new SFVec3f(calls, got, 0); }
          ]]>
        </Script>
        <ROUTE fromNode="T" fromField="fraction_changed" toNode="S" toField="set_a"/>
        <ROUTE fromNode="T" fromField="time" toNode="S" toField="set_b"/>
        <ROUTE fromNode="S" fromField="out" toNode="Out" toField="set_translation"/>"#,
    );
    let mut js = JsHost::new(&s, |_| None);
    s.advance_with(1.0, Some(&mut js));
    s.advance_with(2.0, Some(&mut js));
    let at = s.draws[0].transform.transform_point3(Vec3::ZERO);
    // Two frames, two events each: eventsProcessed ran twice, after both events each time.
    assert_eq!(at, Vec3::new(2.0, 4.0, 0.0), "{:?}", js.log);
}

/// "Counted, never silently dropped": a ROUTE into a field this renderer does not animate is reported.
#[test]
fn routes_into_fields_that_are_not_animated_are_reported() {
    let s = scene(
        "<Viewpoint DEF='V'/><SpotLight DEF='L'/><Transform DEF='X'><Shape><Box/></Shape></Transform>
         <PositionInterpolator DEF='P' key='0 1' keyValue='0 0 0, 1 1 1'/>
         <ScalarInterpolator DEF='S' key='0 1' keyValue='0 1'/>
         <ROUTE fromNode='P' fromField='value_changed' toNode='V' toField='set_position'/>
         <ROUTE fromNode='S' fromField='value_changed' toNode='L' toField='set_cutOffAngle'/>
         <ROUTE fromNode='P' fromField='value_changed' toNode='X' toField='set_translation'/>",
    );
    let ignored: Vec<&String> = s.report.ignored.keys().collect();
    assert!(ignored.iter().any(|k| k.contains("Viewpoint.position")), "{ignored:?}");
    assert!(ignored.iter().any(|k| k.contains("SpotLight.cutOffAngle")), "{ignored:?}");
    assert!(!ignored.iter().any(|k| k.contains("Transform")), "{ignored:?}");
    assert_eq!(s.report.stats.routes, 1);
}
