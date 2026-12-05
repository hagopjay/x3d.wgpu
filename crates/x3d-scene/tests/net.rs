//! S8 slice witness: two replicas of one scene, concurrent conflicting edits over a reordering network.
//! Witness: they converge (same state digest), and replaying the recorded session reproduces every
//! per-tick digest. Controls (must fail): arrival-order apply diverges; a dropped op is reported as a gap;
//! a tampered recording does not replay to the same trace.
use glam::Vec3;
use x3d_scene::net::{Event, Session};
use x3d_scene::runtime::Value;

const SCENE: &str = r#"<X3D version='4.0'><Scene>
<MetadataString name='sync' value='"Crate" "Paint" "Lamp"'/>
<Transform DEF='Crate'><Shape><Appearance><Material DEF='Paint' diffuseColor='0.8 0.5 0.2'/></Appearance><Box/></Shape></Transform>
<Transform DEF='Lamp' translation='2 0 0'><Shape><Appearance><Material/></Appearance><Sphere/></Shape></Transform>
<Transform DEF='Spinner' translation='-2 0 0'><Shape><Appearance><Material/></Appearance><Cone/></Shape></Transform>
<TimeSensor DEF='Clock' cycleInterval='4' loop='true'/>
<OrientationInterpolator DEF='Turn' key='0 0.5 1' keyValue='0 1 0 0 0 1 0 3.14159 0 1 0 6.28318'/>
<ROUTE fromNode='Clock' fromField='fraction_changed' toNode='Turn' toField='set_fraction'/>
<ROUTE fromNode='Turn' fromField='value_changed' toNode='Spinner' toField='set_rotation'/>
</Scene></X3D>"#;

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A recorded two-replica session: random edits on shared fields, each op delivered 1-12 ticks later.
fn record(seed: u64) -> Session {
    let mut rng = Rng(seed);
    let ticks = 300;
    let mut s = Session { dt: 1.0 / 30.0, ticks: vec![Vec::new(); ticks] };
    let mut seq = [0u64; 2];
    for k in 0..220 {
        for r in 0..2u32 {
            if rng.f() < 0.12 {
                let (def, field, value) = match (rng.f() * 3.0) as u32 {
                    0 => (
                        "Crate",
                        "translation",
                        Value::Vec3(Vec3::new(rng.f() * 4.0 - 2.0, rng.f(), rng.f() * 4.0 - 2.0)),
                    ),
                    1 => ("Paint", "diffuseColor", Value::Vec3(Vec3::new(rng.f(), rng.f(), rng.f()))),
                    _ => ("Lamp", "scale", Value::Vec3(Vec3::splat(0.5 + rng.f()))),
                };
                s.ticks[k].push(Event::Edit { replica: r, def: def.into(), field: field.into(), value });
                seq[r as usize] += 1;
                let lag = 1 + (rng.f() * 12.0) as usize;
                s.ticks[k + lag].push(Event::Deliver { to: 1 - r, sender: r, seq: seq[r as usize] });
            }
        }
    }
    // A deliberate conflict at the end: both replicas paint the crate in the same tick, each op 5 ticks in flight.
    for (r, c) in [(0u32, Vec3::new(1.0, 0.0, 0.0)), (1, Vec3::new(0.0, 0.0, 1.0))] {
        s.ticks[240].push(Event::Edit {
            replica: r,
            def: "Paint".into(),
            field: "diffuseColor".into(),
            value: Value::Vec3(c),
        });
        seq[r as usize] += 1;
        s.ticks[245].push(Event::Deliver { to: 1 - r, sender: r, seq: seq[r as usize] });
    }
    s
}

fn scene() -> x3d_scene::Scene {
    let mut s = x3d_scene::parse_str(SCENE).expect("parse");
    s.advance(0.0);
    s
}

#[test]
fn replicas_converge_and_a_recorded_session_replays_exactly() {
    let base = scene();
    let session = record(0xA5A5_1234);
    let edits = session.ticks.iter().flatten().filter(|e| matches!(e, Event::Edit { .. })).count();
    let live = session.play(&base, 2, true);
    let (a, b) = (&live[0], &live[1]);
    eprintln!(
        "{edits} edits over {} ticks; final digests {:x} {:x}",
        session.ticks.len(),
        a.trace.last().unwrap(),
        b.trace.last().unwrap()
    );
    assert!(edits > 30, "the session should have plenty of concurrent edits");
    assert_eq!(a.trace.last(), b.trace.last(), "replicas did not converge");
    assert!(a.gaps.is_empty() && b.gaps.is_empty());
    // the shared fields really changed, and the unshared animation ran on both
    assert_ne!(a.trace[0], *a.trace.last().unwrap());
    // Replay: a fresh pair, the same recording, the same trace at every tick.
    let again = session.play(&base, 2, true);
    assert_eq!(again[0].trace, a.trace, "replica 0 did not replay to the same trace");
    assert_eq!(again[1].trace, b.trace, "replica 1 did not replay to the same trace");
}

#[test]
fn control_arrival_order_diverges() {
    let base = scene();
    let session = record(0xA5A5_1234);
    let naive = session.play(&base, 2, false);
    eprintln!("arrival order: final digests {:x} {:x}", naive[0].trace.last().unwrap(), naive[1].trace.last().unwrap());
    assert_ne!(naive[0].trace.last(), naive[1].trace.last(), "without LWW order the replicas should disagree");
}

#[test]
fn control_a_dropped_op_is_detected() {
    let base = scene();
    let mut session = record(0xA5A5_1234);
    // Lose replica 0's 5th op on its way to replica 1.
    for t in &mut session.ticks {
        t.retain(|e| !matches!(e, Event::Deliver { to: 1, sender: 0, seq: 5 }));
    }
    let reps = session.play(&base, 2, true);
    eprintln!("gaps seen by replica 1: {:?}", reps[1].gaps);
    assert_eq!(reps[1].gaps, vec![(0, 5)], "the lost op must be reported");
    assert!(reps[0].gaps.is_empty());
}

#[test]
fn control_a_tampered_recording_does_not_replay() {
    let base = scene();
    let session = record(0xA5A5_1234);
    let live = session.play(&base, 2, true);
    let mut bad = session.clone();
    'outer: for t in &mut bad.ticks {
        for e in t.iter_mut() {
            if let Event::Edit { def, value, .. } = e
                && def == "Paint"
            {
                *value = Value::Vec3(Vec3::new(0.0, 1.0, 0.0));
                break 'outer;
            }
        }
    }
    let replay = bad.play(&base, 2, true);
    assert_ne!(replay[0].trace, live[0].trace, "a changed op must change the trace");
}
