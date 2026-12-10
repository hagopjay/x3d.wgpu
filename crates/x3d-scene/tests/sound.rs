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
