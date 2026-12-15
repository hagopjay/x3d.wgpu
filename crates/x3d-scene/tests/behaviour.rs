//! Clicks, triggers, `visible` events and the virtual-clock sampler
//! (`x3d_scene::probe`), the x3d.wgpu side of the cross-engine behaviour judge.

use glam::Vec3;
use x3d_scene::probe::{Click, Probe, Reading, record};
use x3d_scene::{Scene, parse_str};

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

/// A box that slides up 1 m over 2 s once it is clicked.
const TOUCH: &str = "
  <Transform DEF='Box'><Shape><Box/></Shape><TouchSensor DEF='Touch'/></Transform>
  <TimeSensor DEF='Clock' cycleInterval='2'/>
  <PositionInterpolator DEF='Path' key='0 1' keyValue='0 0 0 0 1 0'/>
  <ROUTE fromNode='Touch' fromField='touchTime' toNode='Clock' toField='startTime'/>
  <ROUTE fromNode='Clock' fromField='fraction_changed' toNode='Path' toField='set_fraction'/>
  <ROUTE fromNode='Path' fromField='value_changed' toNode='Box' toField='translation'/>";

fn y(r: &Option<Reading>) -> f32 {
    match r {
        Some(Reading::Trs { translation, .. }) => translation.y,
        other => panic!("not a transform reading: {other:?}"),
    }
}

fn value(r: &Option<Reading>) -> Vec<f32> {
    r.as_ref().expect("a reading").values().to_vec()
}

#[test]
fn a_click_starts_a_one_shot_clock_at_the_click_time() {
    let mut s = scene(TOUCH);
    assert_eq!(s.report.stats.routes, 3, "the TouchSensor ROUTE is wired");
    let probes = [Probe::Transform { def: "Box".into() }];
    let rec = record(&mut s, &probes, &[Click { group: "Box".into(), at: 0.5 }], 3.0, 0.25);
    assert_eq!(rec.times.len(), 13);
    assert_eq!(rec.clicks[0].sensors.len(), 1, "the sibling TouchSensor took the click");
    let ys: Vec<f32> = rec.rows.iter().map(|r| y(&r[0])).collect();
    // Still before the click; then (t − 0.5) / 2 of the way; then held at the end.
    assert_eq!(&ys[..3], &[0.0, 0.0, 0.0]);
    assert!((ys[4] - 0.25).abs() < 1e-6, "t = 1.0 → {}", ys[4]);
    assert!((ys[8] - 0.75).abs() < 1e-6, "t = 2.0 → {}", ys[8]);
    assert!((ys[12] - 1.0).abs() < 1e-6, "t = 3.0 → {}", ys[12]);
}

#[test]
fn the_same_inputs_give_the_same_recording() {
    let run = || {
        let mut s = scene(TOUCH);
        record(
            &mut s,
            &[Probe::Transform { def: "Box".into() }],
            &[Click { group: "Box".into(), at: 0.37 }],
            3.0,
            1.0 / 60.0,
        )
    };
    assert_eq!(run(), run());
}

#[test]
fn an_active_time_sensor_ignores_a_second_start() {
    // 19775-1 8.4.1: set_startTime is ignored while the sensor is active.
    let mut s = scene(TOUCH);
    let clicks = [Click { group: "Box".into(), at: 0.5 }, Click { group: "Box".into(), at: 1.5 }];
    let rec = record(&mut s, &[Probe::Transform { def: "Box".into() }], &clicks, 2.5, 0.5);
    let ys: Vec<f32> = rec.rows.iter().map(|r| y(&r[0])).collect();
    assert!((ys[4] - 0.75).abs() < 1e-6, "t = 2.0 still runs from the first click: {ys:?}");
    // Once it has finished, a new click restarts it.
    let clicks = [Click { group: "Box".into(), at: 0.0 }, Click { group: "Box".into(), at: 2.5 }];
    let mut s = scene(TOUCH);
    let rec = record(&mut s, &[Probe::Transform { def: "Box".into() }], &clicks, 3.5, 0.5);
    let ys: Vec<f32> = rec.rows.iter().map(|r| y(&r[0])).collect();
    assert!((ys[6] - 0.25).abs() < 1e-6, "t = 3.0 is 0.5 s into the second run: {ys:?}");
}

#[test]
fn a_click_reaches_only_the_lowest_sensors() {
    let s = scene(
        "<Transform DEF='Outer'><TouchSensor DEF='High'/>
           <Group DEF='Inner'><TouchSensor DEF='LowA'/><TouchSensor DEF='LowB'/><Shape><Box/></Shape></Group>
         </Transform>
         <TimeSensor DEF='T'/>
         <ROUTE fromNode='High' fromField='touchTime' toNode='T' toField='startTime'/>
         <ROUTE fromNode='LowA' fromField='touchTime' toNode='T' toField='startTime'/>
         <ROUTE fromNode='LowB' fromField='touchTime' toNode='T' toField='startTime'/>",
    );
    let names = |v: Vec<u32>| v.into_iter().map(|i| s.animation.names[i as usize].clone()).collect::<Vec<_>>();
    assert_eq!(names(s.touch_sensors("Inner")), ["LowA", "LowB"], "both siblings fire");
    assert_eq!(names(s.touch_sensors("Outer")), ["High"]);
    assert!(s.touch_sensors("Nowhere").is_empty());
}

#[test]
fn a_disabled_sensor_ignores_clicks() {
    let mut s = scene(&TOUCH.replace("<TouchSensor DEF='Touch'/>", "<TouchSensor DEF='Touch' enabled='false'/>"));
    let rec =
        record(&mut s, &[Probe::Transform { def: "Box".into() }], &[Click { group: "Box".into(), at: 0.1 }], 2.0, 0.5);
    assert!(rec.rows.iter().all(|r| y(&r[0]) == 0.0));
}

#[test]
fn a_boolean_trigger_turns_a_touch_time_into_true() {
    let mut s = scene(
        "<Group DEF='G'><TouchSensor DEF='Touch'/><Shape><Box/></Shape></Group>
         <Switch DEF='Sw' whichChoice='-1'><Shape><Box/></Shape></Switch>
         <BooleanTrigger DEF='BT'/><IntegerTrigger DEF='IT' integerKey='0'/>
         <ROUTE fromNode='Touch' fromField='touchTime' toNode='BT' toField='set_triggerTime'/>
         <ROUTE fromNode='BT' fromField='triggerTrue' toNode='IT' toField='set_boolean'/>
         <ROUTE fromNode='IT' fromField='triggerValue' toNode='Sw' toField='whichChoice'/>",
    );
    let probe = [Probe::SwitchChild { def: "Sw".into(), child: 0, child_visible: true }];
    let rec = record(&mut s, &probe, &[Click { group: "G".into(), at: 0.2 }], 0.4, 0.2);
    let shown: Vec<f32> = rec.rows.iter().map(|r| value(&r[0])[0]).collect();
    assert_eq!(shown, [0.0, 1.0, 1.0]);
}

#[test]
fn press_and_release_are_separate_timestamps() {
    // isActive goes TRUE then FALSE; a BooleanFilter's inputNegate turns the release into
    // the TRUE an IntegerTrigger honours (30.4.6: FALSE is not), which sets the Switch.
    let mut s = scene(
        "<Switch DEF='Sw' whichChoice='0'><Shape><Box/></Shape><Shape><Sphere/></Shape></Switch>
         <Transform DEF='Pad'><TouchSensor DEF='Touch'/><Shape><Box/></Shape></Transform>
         <BooleanFilter DEF='F'/><IntegerTrigger DEF='IT' integerKey='1'/>
         <ROUTE fromNode='Touch' fromField='isActive' toNode='F' toField='set_boolean'/>
         <ROUTE fromNode='F' fromField='inputNegate' toNode='IT' toField='set_boolean'/>
         <ROUTE fromNode='IT' fromField='triggerValue' toNode='Sw' toField='whichChoice'/>",
    );
    let probe = [Probe::SwitchChild { def: "Sw".into(), child: 1, child_visible: true }];
    let rec = record(&mut s, &probe, &[Click { group: "Pad".into(), at: 0.5 }], 1.0, 0.5);
    let shown: Vec<f32> = rec.rows.iter().map(|r| value(&r[0])[0]).collect();
    assert_eq!(shown, [0.0, 1.0, 1.0]);
}

#[test]
fn a_time_trigger_starts_a_clock_from_is_active() {
    let mut s = scene(
        "<Transform DEF='Box'><TouchSensor DEF='Touch'/><Shape><Box/></Shape></Transform>
         <TimeTrigger DEF='TT'/><TimeSensor DEF='Clock' cycleInterval='1'/>
         <PositionInterpolator DEF='P' key='0 1' keyValue='0 0 0 2 0 0'/>
         <ROUTE fromNode='Touch' fromField='isActive' toNode='TT' toField='set_boolean'/>
         <ROUTE fromNode='TT' fromField='triggerTime' toNode='Clock' toField='startTime'/>
         <ROUTE fromNode='Clock' fromField='fraction_changed' toNode='P' toField='set_fraction'/>
         <ROUTE fromNode='P' fromField='value_changed' toNode='Box' toField='translation'/>",
    );
    let rec = record(
        &mut s,
        &[Probe::Transform { def: "Box".into() }],
        &[Click { group: "Box".into(), at: 0.25 }],
        1.0,
        0.25,
    );
    let x: Vec<f32> = rec
        .rows
        .iter()
        .map(|r| match r[0] {
            Some(Reading::Trs { translation, .. }) => translation.x,
            _ => f32::NAN,
        })
        .collect();
    assert_eq!(x, [0.0, 0.0, 0.5, 1.0, 1.5]);
}

#[test]
fn visible_events_hide_and_show_a_subtree() {
    // X3D 4 `visible` driven by a BooleanSequencer; the hidden-at-load Group
    // is kept (behind a pseudo-switch) because a ROUTE can show it.
    let mut s = scene(
        "<Group DEF='Lamp' visible='false'><Shape><Sphere/></Shape></Group>
         <Transform DEF='Spin'><Shape><Box/></Shape></Transform>
         <TimeSensor DEF='T' cycleInterval='2' loop='true'/>
         <BooleanSequencer DEF='B' key='0 0.5' keyValue='true false'/>
         <ROUTE fromNode='T' fromField='fraction_changed' toNode='B' toField='set_fraction'/>
         <ROUTE fromNode='B' fromField='value_changed' toNode='Lamp' toField='visible'/>
         <ROUTE fromNode='B' fromField='value_changed' toNode='Spin' toField='set_visible'/>",
    );
    assert_eq!(s.draws.len(), 2, "the hidden Group is kept");
    let shown = |s: &Scene| -> Vec<bool> { s.draws.iter().map(|d| s.switched_on(&d.switches)).collect() };
    assert_eq!(shown(&s), [false, true], "as loaded");
    s.advance(0.25);
    assert_eq!(shown(&s), [true, true]);
    s.advance(1.5);
    assert_eq!(shown(&s), [false, false]);
    let probes = [Probe::Visible { def: "Lamp".into() }, Probe::Visible { def: "Spin".into() }];
    assert_eq!(value(&probes[0].read(&s)), [0.0]);
    s.advance(2.25);
    assert_eq!(value(&probes[1].read(&s)), [1.0]);
}

#[test]
fn material_probes_read_colour_and_opacity() {
    let mut s = scene(
        "<Shape><Appearance><Material DEF='M' diffuseColor='1 0 0' emissiveColor='0 0 0'/></Appearance><Box/></Shape>
         <Shape><Appearance><UnlitMaterial DEF='U' emissiveColor='0 1 0'/></Appearance><Box/></Shape>
         <TimeSensor DEF='T' cycleInterval='2' loop='true'/>
         <ScalarInterpolator DEF='Fade' key='0 1' keyValue='0 1'/>
         <ColorInterpolator DEF='Glow' key='0 1' keyValue='0 0 0.2, 0 0 1'/>
         <ROUTE fromNode='T' fromField='fraction_changed' toNode='Fade' toField='set_fraction'/>
         <ROUTE fromNode='Fade' fromField='value_changed' toNode='M' toField='transparency'/>
         <ROUTE fromNode='T' fromField='fraction_changed' toNode='Glow' toField='set_fraction'/>
         <ROUTE fromNode='Glow' fromField='value_changed' toNode='M' toField='emissiveColor'/>
         <ROUTE fromNode='Glow' fromField='value_changed' toNode='U' toField='emissiveColor'/>",
    );
    s.advance(0.5);
    let base = Probe::Material { def: "M".into(), emissive: false, unlit: false };
    let glow = Probe::Material { def: "M".into(), emissive: true, unlit: false };
    let unlit = Probe::Material { def: "U".into(), emissive: false, unlit: true };
    assert_eq!(value(&base.read(&s)), [1.0, 0.0, 0.0, 0.75]);
    let g = value(&glow.read(&s));
    assert!((Vec3::from_slice(&g) - Vec3::new(0.0, 0.0, 0.4)).length() < 1e-5, "{g:?}");
    assert_eq!(value(&unlit.read(&s)).len(), 4);
    assert!((value(&unlit.read(&s))[2] - 0.4).abs() < 1e-5);
}

#[test]
fn probes_of_unrouted_nodes_read_nothing() {
    let s = scene("<Transform DEF='Still'><Shape><Box/></Shape></Transform>");
    assert_eq!(Probe::Transform { def: "Still".into() }.read(&s), None);
}

#[test]
fn a_loop_sends_fraction_one_at_each_cycle_boundary() {
    // 19775-1 8.4.1: at an exact multiple of cycleInterval after the start,
    // fraction_changed is 1 (the end of the cycle), not 0.
    let mut s = scene(
        "<Transform DEF='Saw'><Shape><Box/></Shape></Transform>
         <TimeSensor DEF='T' cycleInterval='0.5' loop='true'/>
         <PositionInterpolator DEF='P' key='0 1' keyValue='0 0 0 4 0 0'/>
         <ROUTE fromNode='T' fromField='fraction_changed' toNode='P' toField='set_fraction'/>
         <ROUTE fromNode='P' fromField='value_changed' toNode='Saw' toField='translation'/>",
    );
    let rec = record(&mut s, &[Probe::Transform { def: "Saw".into() }], &[], 1.0, 0.25);
    let x: Vec<f32> = rec
        .rows
        .iter()
        .map(|r| match r[0] {
            Some(Reading::Trs { translation, .. }) => translation.x,
            _ => f32::NAN,
        })
        .collect();
    assert_eq!(x, [0.0, 2.0, 4.0, 2.0, 4.0]);
}
