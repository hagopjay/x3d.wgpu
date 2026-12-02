//! Scripts inside a PROTO: a `Flock` PROTO wraps a Group of boids and the Wasm
//! boids Script that moves them. Two instances, A (cohesion 0.8) and B (0.5).
//!
//! Witnesses:
//!   1. The PROTO scene equals the same scene written out by hand, bit for bit,
//!      over 600 frames (both groups' positions, both lamps).
//!   2. Each instance equals the native boids reference run with its own cohesion,
//!      so the instance's `cohesion` really reached its own guest.
//!   3. An SAI event into `B.predator` reaches B's guest only (B's lamp lights, A's
//!      does not), and only when the caller hands `inject_with` the Script host.
//!
//! Controls (each must fail witness 2):
//!   A. the body drops the `cohesion` connect: B runs at the body default 0.8;
//!   B. B's `bind` names A's group (as it would if the expander did not scope it):
//!      both guests write group A.
//!
//! Run with `cargo test -p x3d-scene --features wasm-script --release --test proto_script -- --nocapture`.
#![cfg(feature = "wasm-script")]
#![allow(clippy::unwrap_used, clippy::needless_range_loop)]

use glam::Vec3;
use x3d_scene::runtime::{AnimNode, Local, Target, Value};
use x3d_scene::script::{DEFAULT_BUDGET, ScriptRunner};
use x3d_scene::{Scene, parse_str};

mod reference {
    include!("../../../guests/boids/src/core.rs");
}

const N: usize = 128;
const DT: f32 = 1.0 / 60.0;
const FRAMES: usize = 600;

fn fixture(name: &str) -> Option<Vec<u8>> {
    std::fs::read(format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).ok()
}

/// N boids on a jittered grid; the first carries the shared Shape (`dot` is its DEF).
fn boids(dot: &str) -> String {
    let mut s = String::new();
    for i in 0..N {
        let (x, y, z) = ((i % 8) as f32 * 0.5 - 1.75, ((i / 8) % 8) as f32 * 0.5 - 1.75, (i / 64) as f32 * 0.5 - 0.25);
        let j = (i as f32 * 0.618).fract() * 0.1;
        let shape = if i == 0 {
            format!("<Shape DEF='{dot}'><Appearance><Material/></Appearance><Sphere radius='0.05'/></Shape>")
        } else {
            format!("<Shape USE='{dot}'/>")
        };
        s.push_str(&format!("<Transform translation='{} {} {}'>{shape}</Transform>", x + j, y - j, z + j * 0.5));
    }
    s
}

/// The boids Script's fields, in the order the guest numbers them.
fn script_fields(cohesion: Option<&str>) -> String {
    let value = cohesion.map_or(String::new(), |c| format!(" value='{c}'"));
    format!(
        "<field name='cohesion' type='SFFloat' accessType='initializeOnly'{value}/>\
         <field name='predator' type='SFVec3f' accessType='inputOnly'/>\
         <field name='alarm' type='SFBool' accessType='outputOnly'/>\
         <field name='hang' type='SFBool' accessType='inputOnly'/>\
         <field name='rogue' type='SFBool' accessType='inputOnly'/>"
    )
}

/// Predator, lamps and the routes every variant shares; `p` maps (instance, field)
/// to the (node, field) a ROUTE names.
fn world(p: impl Fn(&str, &str) -> (String, String)) -> String {
    let mut s = String::from(
        "<Transform DEF='PredMark'><Shape><Sphere radius='0.2'/></Shape></Transform>\
         <TimeSensor DEF='Clock' cycleInterval='10' loop='true'/>\
         <PositionInterpolator DEF='Path' key='0 0.5 1' keyValue='-8 0.3 0.2 0 0.2 0.1 8 0.3 0.2'/>\
         <ROUTE fromNode='Clock' fromField='fraction_changed' toNode='Path' toField='set_fraction'/>\
         <ROUTE fromNode='Path' fromField='value_changed' toNode='PredMark' toField='set_translation'/>",
    );
    for i in ["A", "B"] {
        let (pn, pf) = p(i, "predator");
        let (an, af) = p(i, "alarm");
        s.push_str(&format!(
            "<Switch DEF='Lamp{i}' whichChoice='-1'><Shape><Box size='.3 .3 .3'/></Shape></Switch>\
             <IntegerTrigger DEF='Trig{i}' integerKey='0'/>\
             <ROUTE fromNode='Path' fromField='value_changed' toNode='{pn}' toField='{pf}'/>\
             <ROUTE fromNode='{an}' fromField='{af}' toNode='Trig{i}' toField='set_boolean'/>\
             <ROUTE fromNode='Trig{i}' fromField='triggerValue' toNode='Lamp{i}' toField='set_whichChoice'/>"
        ));
    }
    s
}

/// The PROTO scene. `connect_cohesion: false` is control A.
fn proto_scene(connect_cohesion: bool, predator_routes: bool) -> String {
    let cohesion_connect =
        if connect_cohesion { "<connect nodeField='cohesion' protoField='cohesion'/>" } else { "" };
    let mut w = world(|i, f| (i.to_owned(), f.to_owned()));
    if !predator_routes {
        w = w.replace("toNode='A' toField='predator'", "toNode='PredMark' toField='set_scale'");
        w = w.replace("toNode='B' toField='predator'", "toNode='PredMark' toField='set_scale'");
    }
    format!(
        "<X3D profile='Immersive' version='4.0'><Scene>\
         <ProtoDeclare name='Flock'>\
           <ProtoInterface>\
             <field name='cohesion' type='SFFloat' accessType='initializeOnly' value='0.8'/>\
             <field name='predator' type='SFVec3f' accessType='inputOnly'/>\
             <field name='alarm' type='SFBool' accessType='outputOnly'/>\
           </ProtoInterface>\
           <ProtoBody>\
             <Group DEF='Swarm'>{boids}</Group>\
             <Script DEF='Brain' url='\"boids.wasm\"'>\
               {fields}\
               <IS>{cohesion_connect}\
                 <connect nodeField='predator' protoField='predator'/>\
                 <connect nodeField='alarm' protoField='alarm'/>\
               </IS>\
               <MetadataString name='bind' value='\"Swarm\" \"translation\" \"rw\"'/>\
             </Script>\
           </ProtoBody>\
         </ProtoDeclare>\
         <Transform translation='-5 0 0'><ProtoInstance DEF='A' name='Flock'><fieldValue name='cohesion' value='0.8'/></ProtoInstance></Transform>\
         <Transform translation='5 0 0'><ProtoInstance DEF='B' name='Flock'><fieldValue name='cohesion' value='0.5'/></ProtoInstance></Transform>\
         {w}\
         </Scene></X3D>",
        boids = boids("Dot"),
        fields = script_fields(Some("0.8")),
    )
}

/// The same scene with the PROTO written out by hand.
fn by_hand() -> String {
    let mut s = String::from("<X3D profile='Immersive' version='4.0'><Scene>");
    for (i, x, c) in [("A", -5, "0.8"), ("B", 5, "0.5")] {
        s.push_str(&format!(
            "<Transform translation='{x} 0 0'><Group DEF='{i}_Swarm'>{boids}</Group>\
             <Script DEF='{i}_Brain' url='\"boids.wasm\"'>{fields}\
               <MetadataString name='bind' value='\"{i}_Swarm\" \"translation\" \"rw\"'/></Script></Transform>",
            boids = boids(&format!("{i}_Dot")),
            fields = script_fields(Some(c)),
        ));
    }
    s.push_str(&world(|i, f| (format!("{i}_Brain"), f.to_owned())));
    s.push_str("</Scene></X3D>");
    s
}

fn translation(s: &Scene, anim: u32) -> [f32; 3] {
    let Some(AnimNode::Target(Target::Transform { nodes, .. })) = s.animation.nodes.get(anim as usize) else {
        panic!("not a Transform target")
    };
    let Local::Trs(t) = &s.nodes[nodes[0] as usize].local else { panic!() };
    t.translation.to_array()
}

fn anim_of(s: &Scene, def: &str) -> u32 {
    s.animation.names.iter().position(|n| n == def).unwrap_or_else(|| panic!("no {def}")) as u32
}

fn lamp(s: &Scene, def: &str) -> i32 {
    let Some(AnimNode::Target(Target::Switch(ids))) = s.animation.nodes.get(anim_of(s, def) as usize) else {
        panic!()
    };
    s.switches[ids[0] as usize]
}

/// One run: positions of each Script's bound group (in Script order), both lamps,
/// and the native reference for each cohesion, driven by the same predator.
struct Run {
    groups: Vec<Vec<[f32; 3]>>,
    reference: Vec<Vec<[f32; 3]>>,
    lamps: [i32; 2],
    receipt: Vec<String>,
}

fn run(xml: &str, cohesions: [f32; 2], frames: usize) -> Run {
    let mut s = parse_str(xml).unwrap();
    assert_eq!(s.scripts.len(), 2, "two Wasm Scripts, one per instance");
    let targets: Vec<Vec<u32>> = s.scripts.iter().map(|d| d.binds[0].targets.clone()).collect();
    for t in &targets {
        assert_eq!(t.len(), N, "each Script binds its own N Transforms");
    }
    let mark = anim_of(&s, "PredMark");
    let mut flocks: Vec<reference::Flock> = cohesions
        .iter()
        .map(|&c| {
            let mut f = reference::Flock::new();
            f.init(N, 1);
            f.cohesion = c;
            f
        })
        .collect();
    let mut ref_pos: Vec<Vec<f32>> =
        targets.iter().map(|t| t.iter().flat_map(|&a| translation(&s, a)).collect()).collect();
    let mut runner = ScriptRunner::new(&s, DEFAULT_BUDGET, fixture);
    for k in 0..frames {
        runner.frame(&mut s, k as f64 * f64::from(DT), DT);
        let m = translation(&s, mark);
        for (f, p) in flocks.iter_mut().zip(&mut ref_pos) {
            f.step(p, DT);
            f.predator = m;
        }
    }
    Run {
        groups: targets.iter().map(|t| t.iter().map(|&a| translation(&s, a)).collect()).collect(),
        reference: ref_pos.iter().map(|p| p.chunks(3).map(|c| [c[0], c[1], c[2]]).collect()).collect(),
        lamps: [lamp(&s, "LampA"), lamp(&s, "LampB")],
        receipt: runner.receipt.lines.clone(),
    }
}

fn max_diff(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    a.iter().zip(b).flat_map(|(p, q)| (0..3).map(move |i| (p[i] - q[i]).abs())).fold(0.0, f32::max)
}

#[test]
fn a_script_inside_a_proto_runs_per_instance_and_matches_the_hand_written_scene() {
    let p = run(&proto_scene(true, true), [0.8, 0.5], FRAMES);
    let h = run(&by_hand(), [0.8, 0.5], FRAMES);
    let d_hand = (0..2).map(|g| max_diff(&p.groups[g], &h.groups[g])).fold(0.0, f32::max);
    let d_ref = [max_diff(&p.groups[0], &p.reference[0]), max_diff(&p.groups[1], &p.reference[1])];
    let apart = max_diff(&p.groups[0], &p.groups[1]);
    eprintln!(
        "{FRAMES} frames, 2 x {N} boids: PROTO vs by hand max |Δ| = {d_hand:e}; A vs native(0.8) {:e}, \
         B vs native(0.5) {:e}; A vs B {apart:.3} m; lamps PROTO {:?} by hand {:?}",
        d_ref[0], d_ref[1], p.lamps, h.lamps
    );
    assert!(p.receipt.is_empty(), "nothing refused: {:?}", p.receipt);
    assert_eq!(d_hand, 0.0, "the PROTO scene equals the hand-written one");
    assert_eq!(p.lamps, h.lamps, "the alarms left each instance by its interface");
    assert_eq!(p.lamps, [0, 0], "both alarms fired");
    assert_eq!(d_ref, [0.0, 0.0], "each instance's guest ran with its own cohesion");
    assert!(apart > 0.01, "the two instances really differ: {apart}");
}

#[test]
fn control_a_a_dropped_cohesion_connect_is_seen() {
    let p = run(&proto_scene(false, true), [0.8, 0.5], FRAMES);
    let d = max_diff(&p.groups[1], &p.reference[1]);
    eprintln!("cohesion connect dropped: B vs native(0.5) max |Δ| = {d:e}");
    assert!(d > 0.0, "B ran at the body default, and the witness must see it");
}

#[test]
fn control_b_a_bind_that_escapes_its_instance_is_seen() {
    let (xml, _) = x3d_scene::proto::expand(&proto_scene(true, true), None).unwrap();
    let binds: Vec<(usize, usize)> = xml
        .match_indices("name=\"bind\" value=\"")
        .map(|(i, m)| {
            let a = i + m.len();
            (a, a + xml[a..].find('"').unwrap())
        })
        .collect();
    assert_eq!(binds.len(), 2, "one bind per instance");
    let (a0, a1) = binds[0];
    let (b0, b1) = binds[1];
    assert_ne!(xml[a0..a1], xml[b0..b1], "the expander scoped each bind to its instance");
    // Point B's bind at A's group, as an unscoped expansion would.
    let mutated = format!("{}{}{}", &xml[..b0], &xml[a0..a1], &xml[b1..]);
    let p = run(&mutated, [0.8, 0.5], 120);
    let d = max_diff(&p.groups[0], &p.reference[0]);
    eprintln!("B bound to A's group: A vs native(0.8) after 120 frames max |Δ| = {d:e}");
    assert!(d > 0.0, "two guests writing one group must fail the witness");
}

#[test]
fn an_sai_event_into_an_instance_reaches_only_its_guest() {
    // No Path→instance routes: the predator only arrives by SAI.
    let xml = proto_scene(true, false);
    let mut with = parse_str(&xml).unwrap();
    let mut without = parse_str(&xml).unwrap();
    let mut r1 = ScriptRunner::new(&with, DEFAULT_BUDGET, fixture);
    let mut r2 = ScriptRunner::new(&without, DEFAULT_BUDGET, fixture);
    for k in 0..3 {
        let t = f64::from(k) * f64::from(DT);
        r1.frame(&mut with, t, DT);
        r2.frame(&mut without, t, DT);
    }
    let into_flock = Value::Vec3(Vec3::new(0.0, 0.0, 0.25));
    let t = 3.0 * f64::from(DT);
    let ev1 = with.inject_with("B", "predator", into_flock, t, Some(&mut r1));
    let ev2 = without.inject("B", "predator", into_flock, t);
    for k in 4..8 {
        let t = f64::from(k) * f64::from(DT);
        r1.frame(&mut with, t, DT);
        r2.frame(&mut without, t, DT);
    }
    let (l1, l2) = ([lamp(&with, "LampA"), lamp(&with, "LampB")], [lamp(&without, "LampA"), lamp(&without, "LampB")]);
    eprintln!("SAI B.predator: with host {ev1:?} lamps {l1:?}; without host {ev2:?} lamps {l2:?}");
    assert_eq!(with.interface("B", "predator").len(), 1, "B.predator is one Script field");
    assert_eq!(l1, [-1, 0], "only B's guest saw the predator, and its alarm lit B's lamp");
    assert_eq!(l2, [-1, -1], "without a host the event is dropped (control)");
}
