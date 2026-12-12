//! X3D 4 Sound is read into graphs a host can play, and moves with its Transform.
#![allow(clippy::unwrap_used)]

use glam::Vec3;

const SCENE: &str = r#"<X3D profile="Full" version="4.0"><Scene>
  <TimeSensor DEF="Clock" loop="true" cycleInterval="4"/>
  <PositionInterpolator DEF="Path" key="0 1" keyValue="0 0 0 10 0 0"/>
  <Transform DEF="Voice" translation="1 2 3">
    <SpatialSound DEF="Snd" location="0 1 0" enableHRTF="true" distanceModel="INVERSE" referenceDistance="1.6">
      <Gain gain="0.5">
        <BiquadFilter DEF="Lp" type="LOWPASS" frequency="900" qualityFactor="2">
          <OscillatorSource DEF="Osc" frequency="220">
            <PeriodicWave DEF="Wave" type="CUSTOM" optionsReal="0 1 0.5" optionsImag="0 0 0"/>
          </OscillatorSource>
        </BiquadFilter>
      </Gain>
    </SpatialSound>
  </Transform>
  <Sound DEF="Old" location="0 0 -2"><AudioClip DEF="Clip" url='"beep.wav"' loop="true"/></Sound>
  <ROUTE fromNode="Clock" fromField="fraction_changed" toNode="Path" toField="set_fraction"/>
  <ROUTE fromNode="Path" fromField="value_changed" toNode="Voice" toField="set_translation"/>
</Scene></X3D>"#;

fn scene() -> x3d_scene::Scene {
    x3d_scene::parse_str(SCENE).unwrap()
}

#[test]
fn graphs_are_read_with_their_inputs() {
    let s = scene();
    assert_eq!(s.sounds.len(), 2, "{}", s.report);
    let spatial = &s.sounds[0].root;
    assert_eq!(spatial.kind, "SpatialSound");
    assert_eq!(spatial.fields["enableHRTF"], "true");
    let gain = &spatial.inputs[0];
    assert_eq!((gain.kind.as_str(), gain.fields["gain"].as_str()), ("Gain", "0.5"));
    let osc = &gain.inputs[0].inputs[0];
    assert_eq!(osc.def.as_deref(), Some("Osc"));
    assert_eq!(osc.inputs[0].kind, "PeriodicWave");
    assert_eq!(s.sounds[1].root.inputs[0].fields["url"], "\"beep.wav\"");
    // Nothing Sound-related is reported lost.
    let r = s.report.to_string();
    for k in ["Sound", "AudioClip", "Gain", "Oscillator", "Biquad", "PeriodicWave"] {
        assert!(!r.contains(k), "{k} in report:\n{r}");
    }
    let json = x3d_scene::sound::to_json(&s.sounds);
    assert!(json.contains(r#""kind":"OscillatorSource","def":"Osc""#), "{json}");
}

#[test]
fn a_sound_moves_with_its_routed_transform() {
    let mut s = scene();
    let g = s.sounds[0].clone();
    let (p0, _) = g.pose(s.nodes[g.node as usize].world);
    assert_eq!(p0, Vec3::new(1.0, 3.0, 3.0));
    s.advance(2.0); // half way along the path
    let (p1, _) = g.pose(s.nodes[g.node as usize].world);
    assert!((p1 - Vec3::new(5.0, 1.0, 0.0)).length() < 1e-4, "{p1}");
}

#[test]
fn use_shares_a_source() {
    let xml = r#"<X3D><Scene>
      <SpatialSound DEF="A"><OscillatorSource DEF="O" frequency="440"/></SpatialSound>
      <SpatialSound DEF="B"><OscillatorSource USE="O"/></SpatialSound>
    </Scene></X3D>"#;
    let s = x3d_scene::parse_str(xml).unwrap();
    assert_eq!(s.sounds[1].root.inputs[0].fields["frequency"], "440");
    assert_eq!(s.sounds[1].root.inputs[0].def.as_deref(), Some("O"));
}

const LIVE: &str = r#"<X3D profile="Full" version="4.0"><Scene>
  <TimeSensor DEF="Clock" loop="true" cycleInterval="2"/>
  <ScalarInterpolator DEF="Env" key="0 1" keyValue="0 1"/>
  <ScalarInterpolator DEF="Sweep" key="0 1" keyValue="220 440"/>
  <SpatialSound DEF="Snd" location="0 0 0">
    <Gain DEF="Vol" gain="0"><OscillatorSource DEF="Osc" frequency="220"/></Gain>
  </SpatialSound>
  <ROUTE fromNode="Clock" fromField="fraction_changed" toNode="Env" toField="set_fraction"/>
  <ROUTE fromNode="Env" fromField="value_changed" toNode="Vol" toField="gain"/>
  <ROUTE fromNode="Clock" fromField="fraction_changed" toNode="Sweep" toField="set_fraction"/>
  <ROUTE fromNode="Sweep" fromField="value_changed" toNode="Osc" toField="set_frequency"/>
</Scene></X3D>"#;

#[test]
fn routed_sound_fields_reach_the_host() {
    let mut s = x3d_scene::parse_str(LIVE).unwrap();
    s.advance(1.0);
    let events = s.take_sound_events();
    let get =
        |def: &str, field: &str| events.iter().find(|e| e.def == def && e.field == field).map(|e| e.value.clone());
    let gain: f32 = get("Vol", "gain").expect("a gain event").parse().unwrap();
    assert!(gain > 0.0 && gain <= 1.0, "gain {gain}");
    let f: f32 = get("Osc", "frequency").expect("a frequency event").parse().unwrap();
    assert!((220.0..=440.0).contains(&f), "frequency {f}");
    // The graph reads the value now, and the queue is drained.
    assert_eq!(s.sounds[0].root.inputs[0].fields["gain"], gain.to_string());
    assert!(s.take_sound_events().is_empty());
    let json = x3d_scene::sound::events_json(&[x3d_scene::sound::SoundEvent {
        def: "Vol".into(),
        field: "gain".into(),
        value: "0.5".into(),
    }]);
    assert_eq!(json, r#"[["Vol","gain","0.5"]]"#);
}
