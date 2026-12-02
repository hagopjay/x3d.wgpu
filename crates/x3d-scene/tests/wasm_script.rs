//! Wasm Script spike: a boids guest drives 256 Transforms through a bound
//! Group, takes a predator by ROUTE, and sends an alarm out by ROUTE.
//!
//! Witness: the guest's positions equal a native build of the same boids
//! source, bit for bit, over 600 frames, and the alarm reaches a Switch.
//! Controls (each must fail the witness or be refused):
//!   A. cohesion one ulp higher in the X3D file: positions must differ;
//!   B. a guest that loops forever is stopped by its budget and the scene goes on;
//!   C. a guest that emits to an input field and to a field that doesn't exist is refused.
//!
//! Run with `cargo test -p x3d-scene --features wasm-script --release --test wasm_script -- --nocapture`.
#![cfg(feature = "wasm-script")]
#![allow(clippy::unwrap_used, dead_code, clippy::needless_range_loop)]

use std::time::Instant;

use x3d_scene::runtime::{AnimNode, Local, Target};
use x3d_scene::script::{DEFAULT_BUDGET, ScriptRunner};
use x3d_scene::{Scene, parse_str};

mod reference {
    include!("../../../guests/boids/src/core.rs");
}

const N: usize = 256;
const DT: f32 = 1.0 / 60.0;

fn fixture(name: &str) -> Option<Vec<u8>> {
    std::fs::read(format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).ok()
}

/// The scene: N boids on a jittered grid, a predator that sweeps through them,
/// and (with `late`) an event at t = 1 s routed to the guest's `hang` or `rogue` field.
fn scene(cohesion: &str, late: Option<&str>) -> String {
    let mut boids = String::new();
    for i in 0..N {
        let (x, y, z) = ((i % 8) as f32 * 0.5 - 1.75, ((i / 8) % 8) as f32 * 0.5 - 1.75, (i / 64) as f32 * 0.5 - 0.75);
        let j = (i as f32 * 0.618).fract() * 0.1;
        boids.push_str(&format!(
            "<Transform translation='{} {} {}'><Shape USE='Dot'/></Transform>",
            x + j,
            y - j,
            z + j * 0.5
        ));
    }
    let late_route = late.map_or(String::new(), |field| {
        format!(
            "<TimeSensor DEF='Late' cycleInterval='0.5' startTime='1000000001'/>\
             <ROUTE fromNode='Late' fromField='isActive' toNode='Flock' toField='{field}'/>"
        )
    });
    format!(
        "<X3D profile='Immersive' version='4.0'><Scene>\
         <Shape DEF='Proto'><Appearance><Material/></Appearance><Sphere radius='0.05'/></Shape>\
         <Group DEF='Swarm'>{boids}</Group>\
         <Transform DEF='PredMark'><Shape><Sphere radius='0.2'/></Shape></Transform>\
         <Switch DEF='Lamp' whichChoice='-1'><Shape><Box size='.3 .3 .3'/></Shape></Switch>\
         <IntegerTrigger DEF='Trig' integerKey='0'/>\
         <TimeSensor DEF='Clock' cycleInterval='10' loop='true'/>\
         <PositionInterpolator DEF='Path' key='0 0.5 1' keyValue='-8 0.3 0.2 0 0.2 0.1 8 0.3 0.2'/>\
         <Script DEF='Flock' url='\"boids.wasm\"'>\
           <field name='cohesion' type='SFFloat' accessType='initializeOnly' value='{cohesion}'/>\
           <field name='predator' type='SFVec3f' accessType='inputOnly'/>\
           <field name='alarm' type='SFBool' accessType='outputOnly'/>\
           <field name='hang' type='SFBool' accessType='inputOnly'/>\
           <field name='rogue' type='SFBool' accessType='inputOnly'/>\
           <MetadataString name='bind' value='\"Swarm\" \"translation\" \"rw\"'/>\
         </Script>\
         <ROUTE fromNode='Clock' fromField='fraction_changed' toNode='Path' toField='set_fraction'/>\
         <ROUTE fromNode='Path' fromField='value_changed' toNode='Flock' toField='predator'/>\
         <ROUTE fromNode='Path' fromField='value_changed' toNode='PredMark' toField='set_translation'/>\
         <ROUTE fromNode='Flock' fromField='alarm' toNode='Trig' toField='set_boolean'/>\
         <ROUTE fromNode='Trig' fromField='triggerValue' toNode='Lamp' toField='set_whichChoice'/>\
         {late_route}\
         </Scene></X3D>"
    )
    .replace("USE='Dot'", "USE='Proto'")
}

fn translation(s: &Scene, anim: u32) -> [f32; 3] {
    let Some(AnimNode::Target(Target::Transform { nodes, .. })) = s.animation.nodes.get(anim as usize) else {
        panic!("not a Transform target")
    };
    let Local::Trs(t) = &s.nodes[nodes[0] as usize].local else { panic!() };
    t.translation.to_array()
}

fn anim_of(s: &Scene, def: &str) -> u32 {
    s.animation.names.iter().position(|n| n == def).unwrap() as u32
}

struct Run {
    pos: Vec<[f32; 3]>,
    reference: Vec<[f32; 3]>,
    lamp: i32,
    alarms: u32,
    receipt: Vec<String>,
    running: usize,
    frame_ms: Vec<f64>,
    fuel: Vec<u64>,
    marks: Vec<[f32; 3]>,
}

fn run(cohesion: &str, late: Option<&str>, frames: usize, metered: bool) -> Run {
    run_with(cohesion, late, frames, metered, DEFAULT_BUDGET)
}

fn run_with(cohesion: &str, late: Option<&str>, frames: usize, metered: bool, budget: u64) -> Run {
    let mut s = parse_str(&scene(cohesion, late)).unwrap();
    assert_eq!(s.scripts.len(), 1, "one Wasm Script");
    let bind = &s.scripts[0].binds[0];
    assert_eq!(bind.targets.len(), N);
    let targets = bind.targets.clone();
    let mark = anim_of(&s, "PredMark");
    let lamp_switch = {
        let Some(AnimNode::Target(Target::Switch(ids))) = s.animation.nodes.get(anim_of(&s, "Lamp") as usize) else {
            panic!()
        };
        ids[0] as usize
    };
    // The native reference starts where the guest starts.
    let mut flock = reference::Flock::new();
    flock.init(N, 1);
    flock.cohesion = 0.8;
    let mut ref_pos: Vec<f32> = targets.iter().flat_map(|&t| translation(&s, t)).collect();
    let mut runner = ScriptRunner::with_metering(&s, budget, metered, fixture);
    let (mut frame_ms, mut fuel, mut marks, mut alarms) = (Vec::new(), Vec::new(), Vec::new(), 0);
    for k in 0..frames {
        let t = k as f64 * f64::from(DT);
        let t0 = Instant::now();
        runner.frame(&mut s, t, DT);
        frame_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        fuel.push(runner.receipt.last_tick_fuel[0]);
        // The reference ticks on the predator the guest had when it ticked (last frame's).
        if flock.step(&mut ref_pos, DT).is_some() {
            alarms += 1;
        }
        let m = translation(&s, mark);
        flock.predator = m;
        marks.push(m);
    }
    Run {
        pos: targets.iter().map(|&t| translation(&s, t)).collect(),
        reference: ref_pos.chunks(3).map(|c| [c[0], c[1], c[2]]).collect(),
        lamp: s.switches[lamp_switch],
        alarms,
        receipt: runner.receipt.lines.clone(),
        running: runner.running(),
        frame_ms,
        fuel,
        marks,
    }
}

fn max_diff(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    a.iter().zip(b).flat_map(|(p, q)| (0..3).map(move |i| (p[i] - q[i]).abs())).fold(0.0, f32::max)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
fn the_guest_matches_its_native_reference_bit_for_bit_and_its_events_flow() {
    let r = run("0.8", None, 600, true);
    let d = max_diff(&r.pos, &r.reference);
    let moved = max_diff(&r.pos, &run("0.8", None, 1, true).pos);
    eprintln!(
        "600 frames, {N} boids: guest vs native max |Δ| = {d:e} m; flock moved up to {moved:.2} m; \
         alarms raised by the reference {}; lamp whichChoice {}; median frame {:.3} ms; median tick fuel {}",
        r.alarms,
        r.lamp,
        median(&mut r.frame_ms.clone()),
        {
            let mut f = r.fuel.clone();
            f.sort();
            f[f.len() / 2]
        }
    );
    assert!(r.receipt.is_empty(), "nothing refused or stopped: {:?}", r.receipt);
    assert!(moved > 0.5, "the guest really moved the Transforms: {moved}");
    assert_eq!(d, 0.0, "bit-identical to the native build of the same source");
    assert!(r.alarms > 0, "the predator passed close enough to raise the alarm");
    assert_eq!(r.lamp, 0, "the alarm left the Script by ROUTE and switched the lamp on (IntegerTrigger key 0)");
}

#[test]
fn control_a_one_ulp_of_cohesion_is_seen() {
    let ulp = f32::from_bits(0.8f32.to_bits() + 1);
    let r = run(&format!("{ulp:.9}"), None, 600, true);
    let d = max_diff(&r.pos, &r.reference);
    eprintln!("cohesion {ulp:.9} (one ulp above 0.8): max |Δ| = {d:e} m after 600 frames");
    assert!(d > 0.0, "the witness must see a one-ulp change");
}

#[test]
fn control_b_a_guest_that_loops_forever_is_stopped_and_the_scene_goes_on() {
    // The host sets the budget from what the guest normally spends: twice its usual tick.
    let normal = run("0.8", None, 30, true);
    let mut fuel = normal.fuel.clone();
    fuel.sort();
    let budget = 2 * fuel[fuel.len() / 2];
    let typical = median(&mut normal.frame_ms[5..].to_vec());
    let r = run_with("0.8", Some("hang"), 120, true, budget);
    let hang_frame = r.frame_ms.iter().cloned().fold(0.0, f64::max);
    let after = median(&mut r.frame_ms[90..].to_vec());
    eprintln!(
        "budget {budget} fuel (2x a normal tick of {typical:.2} ms): the hang costs one frame of {hang_frame:.1} ms, \
         frames after it {after:.3} ms; receipt {:?}",
        r.receipt
    );
    assert_eq!(r.running, 0, "the guest is suspended");
    assert!(r.receipt.iter().any(|l| l.contains("spent its budget")), "{:?}", r.receipt);
    // The bound is in fuel, which is deterministic: the stopped tick spent its budget and not one
    // unit more. wasmi charges a whole block's fuel on entry (`Op::ConsumeFuel`) and stops when
    // what is left is less than the next block's cost, so up to one block's cost can be left over
    // (the v0 guest happened to land on 0; the v1 guest stops with 1 left).
    let worst = *r.fuel.iter().max().unwrap();
    assert!(worst <= budget, "a runaway spends its budget and not one unit more: {worst} > {budget}");
    assert!(budget - worst < 64, "and stops within one block of it: {} left", budget - worst);
    // Time depends on the machine and its load; only a loose sanity bound here.
    assert!(hang_frame < 10.0 * typical + 20.0, "{hang_frame} ms vs typical {typical} ms");
    assert!(after < 1.0, "frames after the stop cost almost nothing: {after} ms");
    // The scene goes on: the predator marker still moves after the guest stopped.
    assert_ne!(r.marks[100], r.marks[119], "ROUTEs still run");
}

#[test]
fn control_c_emits_to_fields_the_guest_may_not_write_are_refused() {
    let r = run("0.8", Some("rogue"), 90, true);
    eprintln!("rogue receipt: {:?}", r.receipt);
    assert!(r.receipt.iter().any(|l| l.contains("emit to predator refused")), "{:?}", r.receipt);
    assert!(r.receipt.iter().any(|l| l.contains("field #9 refused")), "{:?}", r.receipt);
    assert_eq!(r.running, 1, "a refused emit is not a crash");
    assert_eq!(max_diff(&r.pos, &r.reference), 0.0, "and changes nothing else");
}

#[test]
fn what_metering_costs() {
    let (m, u) = (run("0.8", None, 120, true), run("0.8", None, 120, false));
    assert_eq!(max_diff(&m.pos, &u.pos), 0.0, "metering does not change the result");
    let (mm, um) = (median(&mut m.frame_ms[10..].to_vec()), median(&mut u.frame_ms[10..].to_vec()));
    // The same source compiled natively, for scale.
    let mut flock = reference::Flock::new();
    flock.init(N, 1);
    let mut pos: Vec<f32> = (0..3 * N).map(|i| (i as f32 * 0.37).sin() * 2.0).collect();
    let mut native = Vec::new();
    for _ in 0..120 {
        let t0 = Instant::now();
        flock.step(&mut pos, DT);
        native.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let nm = median(&mut native[10..].to_vec());
    eprintln!(
        "median frame, {N} boids: wasmi metered {mm:.3} ms, unmetered {um:.3} ms (metering +{:.1} %); native step {nm:.3} ms (interpreter {:.0}x native)",
        (mm / um - 1.0) * 100.0,
        um / nm
    );
}
