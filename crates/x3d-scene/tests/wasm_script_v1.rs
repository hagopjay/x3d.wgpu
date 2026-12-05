//! Wasm Script v1 (stage S2): several bindings, snapshot and restore, and a tape for other engines.
//!
//! The scene: 256 boids bound read-write (`Swarm`), and six rocks bound read-only (`Rocks`, one of
//! them moved by a PositionInterpolator) that the flock avoids. A predator sweeps through by ROUTE.
//!
//! Witnesses:
//!   1. two bindings: the guest equals the native build of the same source, fed the same rocks, bit
//!      for bit over 600 frames; the read-only rocks are never written back, even when the guest
//!      scribbles on its copy;
//!   2. snapshot at frame 300, restore into a fresh instance on a copy of the scene, run to 600:
//!      the boids, the lamp and the guest's whole memory equal an uninterrupted run's, byte for byte.
//!
//! Controls (each must fail the witness or be refused):
//!   A. without the Rocks binding the flock moves differently (the second binding is seen);
//!   B. a binding larger than the guest's capacity is refused at load;
//!   C. a fresh instance without the restore diverges (the snapshot carries real state);
//!   D. a snapshot with one byte flipped is refused (checksum);
//!   E. one byte of live state flipped and resealed: restored as it says, and the run diverges;
//!   F. a snapshot restored into a different module (one inert custom section added) is refused.
//!
//! The last test writes the hand-off for the JS hosts (`hosts/js`): the module, a tape of the
//! whole run, the snapshot at 300 with the tape after it, and the two damaged snapshots.
//!
//! Run with `cargo test -p x3d-scene --features wasm-script --release --test wasm_script_v1 -- --nocapture`.
#![cfg(feature = "wasm-script")]
#![allow(clippy::unwrap_used, dead_code, clippy::needless_range_loop)]

use std::time::Instant;

use x3d_scene::runtime::{AnimNode, Local, Target};
use x3d_scene::script::{DEFAULT_BUDGET, ScriptRunner, reseal, snapshot_guests};
use x3d_scene::{Scene, parse_str};

mod reference {
    include!("../../../guests/boids/src/core.rs");
}

const N: usize = 256;
const DT: f32 = 1.0 / 60.0;
const ROCKS: [[f32; 3]; 5] = [[0.0, 0.0, 0.0], [1.2, 0.9, 0.0], [-1.1, -1.0, 0.4], [0.9, -1.2, -0.5], [-1.3, 1.1, 0.2]];

fn fixture(name: &str) -> Option<Vec<u8>> {
    std::fs::read(format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).ok()
}

struct Opts {
    rocks_bound: bool,
    /// Extra static rocks (to overflow the guest's 64-rock capacity).
    extra_rocks: usize,
    /// An event at t = 1 s to the guest's `rogue` field.
    rogue: bool,
}

const PLAIN: Opts = Opts { rocks_bound: true, extra_rocks: 0, rogue: false };

fn scene(o: &Opts) -> String {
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
    let mut rocks: String = ROCKS
        .iter()
        .map(|r| format!("<Transform translation='{} {} {}'><Shape USE='Rock'/></Transform>", r[0], r[1], r[2]))
        .collect();
    rocks.push_str("<Transform DEF='Rover' translation='-3 0 0'><Shape USE='Rock'/></Transform>");
    for k in 0..o.extra_rocks {
        rocks.push_str(&format!("<Transform translation='{} 9 9'><Shape USE='Rock'/></Transform>", k as f32 * 0.1));
    }
    let rocks_bind =
        if o.rocks_bound { "<MetadataString name='bind' value='\"Rocks\" \"translation\" \"r\"'/>" } else { "" };
    let rogue = if o.rogue {
        "<TimeSensor DEF='Late' cycleInterval='0.5' startTime='1000000001'/>\
         <ROUTE fromNode='Late' fromField='isActive' toNode='Flock' toField='rogue'/>"
    } else {
        ""
    };
    format!(
        "<X3D profile='Immersive' version='4.0'><Scene>\
         <Shape DEF='Dot'><Appearance><Material/></Appearance><Sphere radius='0.05'/></Shape>\
         <Shape DEF='Rock'><Appearance><Material diffuseColor='.5 .4 .3'/></Appearance><Sphere radius='0.3'/></Shape>\
         <Group DEF='Swarm'>{boids}</Group>\
         <Group DEF='Rocks'>{rocks}</Group>\
         <Transform DEF='PredMark'><Shape><Sphere radius='0.2'/></Shape></Transform>\
         <Switch DEF='Lamp' whichChoice='-1'><Shape><Box size='.3 .3 .3'/></Shape></Switch>\
         <IntegerTrigger DEF='Trig' integerKey='0'/>\
         <TimeSensor DEF='Clock' cycleInterval='10' loop='true'/>\
         <PositionInterpolator DEF='Path' key='0 0.5 1' keyValue='-8 0.3 0.2 0 0.2 0.1 8 0.3 0.2'/>\
         <PositionInterpolator DEF='RoverPath' key='0 0.5 1' keyValue='-3 0 0 3 0.2 0 -3 0 0'/>\
         <Script DEF='Flock' url='\"boids.wasm\"'>\
           <field name='cohesion' type='SFFloat' accessType='initializeOnly' value='0.8'/>\
           <field name='predator' type='SFVec3f' accessType='inputOnly'/>\
           <field name='alarm' type='SFBool' accessType='outputOnly'/>\
           <field name='hang' type='SFBool' accessType='inputOnly'/>\
           <field name='rogue' type='SFBool' accessType='inputOnly'/>\
           <MetadataString name='bind' value='\"Swarm\" \"translation\" \"rw\"'/>\
           {rocks_bind}\
         </Script>\
         <ROUTE fromNode='Clock' fromField='fraction_changed' toNode='Path' toField='set_fraction'/>\
         <ROUTE fromNode='Clock' fromField='fraction_changed' toNode='RoverPath' toField='set_fraction'/>\
         <ROUTE fromNode='RoverPath' fromField='value_changed' toNode='Rover' toField='set_translation'/>\
         <ROUTE fromNode='Path' fromField='value_changed' toNode='Flock' toField='predator'/>\
         <ROUTE fromNode='Path' fromField='value_changed' toNode='PredMark' toField='set_translation'/>\
         <ROUTE fromNode='Flock' fromField='alarm' toNode='Trig' toField='set_boolean'/>\
         <ROUTE fromNode='Trig' fromField='triggerValue' toNode='Lamp' toField='set_whichChoice'/>\
         {rogue}\
         </Scene></X3D>"
    )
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

fn lamp(s: &Scene) -> i32 {
    let Some(AnimNode::Target(Target::Switch(ids))) = s.animation.nodes.get(anim_of(s, "Lamp") as usize) else {
        panic!()
    };
    s.switches[ids[0] as usize]
}

/// Boid and rock positions of a scene (the first two bindings of the one Script).
fn positions(s: &Scene, bind: usize) -> Vec<[f32; 3]> {
    s.scripts[0].binds.get(bind).map_or(Vec::new(), |b| b.targets.iter().map(|&t| translation(s, t)).collect())
}

fn max_diff(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).flat_map(|(p, q)| (0..3).map(move |i| (p[i] - q[i]).abs())).fold(0.0, f32::max)
}

fn frames(runner: &mut ScriptRunner, s: &mut Scene, from: usize, to: usize) -> Vec<f64> {
    let mut ms = Vec::new();
    for k in from..to {
        let t0 = Instant::now();
        runner.frame(s, k as f64 * f64::from(DT), DT);
        ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    ms
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn start(o: &Opts) -> (Scene, ScriptRunner) {
    let s = parse_str(&scene(o)).unwrap();
    let r = ScriptRunner::new(&s, DEFAULT_BUDGET, fixture);
    (s, r)
}

#[test]
fn two_bindings_match_the_native_reference_and_the_read_only_one_is_never_written() {
    let (mut s, mut runner) = start(&Opts { rogue: true, ..PLAIN });
    assert_eq!(runner.slots(0).unwrap().0, 1, "the boids guest speaks ABI v1");
    let rocks0 = positions(&s, 1);
    assert_eq!(rocks0.len(), 6);
    let mut flock = reference::Flock::new();
    flock.init(N, 1);
    flock.cohesion = 0.8;
    let mut ref_pos: Vec<f32> = positions(&s, 0).concat();
    // A bound child's event-graph node carries its Group's name, so find the Rover as rock #5.
    let rover = s.scripts[0].binds[1].targets[5];
    let mark = anim_of(&s, "PredMark");
    let mut nearest_rock = f32::MAX;
    for k in 0..600 {
        // What the guest is given this frame: the rocks as they are now (the Rover moves by ROUTE).
        let obst: Vec<f32> = positions(&s, 1).concat();
        runner.frame(&mut s, f64::from(k) * f64::from(DT), DT);
        flock.step_with(&mut ref_pos, &obst, DT);
        flock.predator = translation(&s, mark);
        for b in positions(&s, 0) {
            for r in obst.chunks(3) {
                let d = (0..3).map(|q| (b[q] - r[q]) * (b[q] - r[q])).sum::<f32>();
                nearest_rock = nearest_rock.min(d);
            }
        }
    }
    let got = positions(&s, 0);
    let want: Vec<[f32; 3]> = ref_pos.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
    let d = max_diff(&got, &want);
    let rocks = positions(&s, 1);
    eprintln!(
        "two bindings, 600 frames: guest vs native max |Δ| = {d:e} m; nearest boid-rock distance {:.2} m; \
         rover at {:?}; static rocks moved {:e} m; receipt {:?}",
        nearest_rock.sqrt(),
        translation(&s, rover),
        max_diff(&rocks[..5], &rocks0[..5]),
        runner.receipt.lines
    );
    assert_eq!(d, 0.0, "bit-identical to the native build fed the same rocks");
    assert!(nearest_rock < 1.0, "boids came within the rocks' 1 m push radius, so the binding was exercised");
    assert_eq!(&rocks[..5], &rocks0[..5], "read-only rocks are never written back (the guest scribbled on its copy)");
    assert_ne!(translation(&s, rover), [-3.0, 0.0, 0.0], "the Rover moves by ROUTE, and the guest read it each frame");
    assert!(runner.receipt.lines.iter().any(|l| l.contains("emit to predator refused")), "the rogue event fired");
}

#[test]
fn control_a_without_the_rocks_binding_the_flock_moves_differently() {
    let (mut a, mut ra) = start(&PLAIN);
    let (mut b, mut rb) = start(&Opts { rocks_bound: false, ..PLAIN });
    frames(&mut ra, &mut a, 0, 600);
    frames(&mut rb, &mut b, 0, 600);
    let d = max_diff(&positions(&a, 0), &positions(&b, 0));
    eprintln!("with vs without the Rocks binding: max |Δ| = {d:.3} m after 600 frames");
    assert!(d > 0.1, "the second binding is seen: {d}");
}

#[test]
fn control_b_a_binding_larger_than_the_guest_holds_is_refused_at_load() {
    // 6 + 59 = 65 rocks: 195 floats, the guest holds 192 (64 rocks).
    let (s, runner) = start(&Opts { extra_rocks: 59, ..PLAIN });
    eprintln!("receipt: {:?}", runner.receipt.lines);
    assert_eq!(runner.running(), 0, "not started");
    assert!(
        runner.receipt.lines.iter().any(|l| l.contains("needs 195 floats; the guest holds 192")),
        "{:?}",
        runner.receipt.lines
    );
    // 64 rocks fit exactly.
    let (_, ok) = start(&Opts { extra_rocks: 58, ..PLAIN });
    assert_eq!(ok.running(), 1, "64 rocks fit: {:?}", ok.receipt.lines);
    drop(s);
}

/// Where a run ends: boids, lamp, guest snapshot.
type End = (Vec<[f32; 3]>, i32, Vec<u8>);

struct Split {
    /// The uninterrupted run at 600: boids, lamp, guest snapshot.
    whole: End,
    /// The scene and the snapshots at frames 299 and 300 of a second run.
    at300: Scene,
    snap299: Vec<u8>,
    snap300: Vec<u8>,
    ms: Vec<f64>,
}

fn split() -> Split {
    let (mut a, mut ra) = start(&PLAIN);
    let ms = frames(&mut ra, &mut a, 0, 600);
    let whole = (positions(&a, 0), lamp(&a), ra.snapshot());
    let (mut b, mut rb) = start(&PLAIN);
    frames(&mut rb, &mut b, 0, 299);
    let snap299 = rb.snapshot();
    frames(&mut rb, &mut b, 299, 300);
    Split { whole, at300: b.clone(), snap299, snap300: rb.snapshot(), ms }
}

/// Continue from frame 300 on a copy of the scene, with a fresh instance given `snap` (or nothing).
fn resume(sp: &Split, snap: Option<&[u8]>) -> Result<End, String> {
    let mut s = sp.at300.clone();
    let mut fresh = ScriptRunner::new(&s, DEFAULT_BUDGET, fixture);
    if let Some(snap) = snap {
        fresh.restore(snap)?;
    }
    frames(&mut fresh, &mut s, 300, 600);
    Ok((positions(&s, 0), lamp(&s), fresh.snapshot()))
}

#[test]
fn snapshot_at_300_restored_into_a_fresh_instance_runs_to_600_bit_identical() {
    let sp = split();
    let (pos, lamp, snap600) = resume(&sp, Some(&sp.snap300)).unwrap();
    let d = max_diff(&pos, &sp.whole.0);
    let mem = |s: &[u8]| {
        let g = &snapshot_guests(s).unwrap()[0];
        s[g.memory.clone()].to_vec()
    };
    let (m1, m2) = (mem(&snap600), mem(&sp.whole.2));
    eprintln!(
        "snapshot {} bytes ({} of guest memory); restored at 300, run to 600: max |Δ| = {d:e} m, lamp {lamp} vs {}, \
         guest memory at 600 equal: {}; median frame {:.2} ms",
        sp.snap300.len(),
        m1.len(),
        sp.whole.1,
        m1 == m2,
        median(sp.ms.clone())
    );
    assert_eq!(d, 0.0, "boids bit-identical to the uninterrupted run");
    assert_eq!(lamp, sp.whole.1, "the lamp too");
    assert!(m1 == m2, "and the guest's whole memory, byte for byte");
    assert_eq!(snap600, sp.whole.2, "so the two snapshots at 600 are the same bytes");
}

#[test]
fn control_c_a_fresh_instance_without_the_restore_diverges() {
    let sp = split();
    let (pos, ..) = resume(&sp, None).unwrap();
    let d = max_diff(&pos, &sp.whole.0);
    eprintln!("fresh instance at 300, no restore: max |Δ| = {d:.3} m at 600");
    assert!(d > 0.01, "the snapshot carries state the scene alone does not: {d}");
}

#[test]
fn control_d_a_snapshot_with_one_byte_flipped_is_refused() {
    let sp = split();
    let mut bad = sp.snap300.clone();
    let mid = bad.len() / 2;
    bad[mid] ^= 0x01;
    let e = resume(&sp, Some(&bad)).unwrap_err();
    eprintln!("byte {mid} of {} flipped: {e}", bad.len());
    assert!(e.contains("checksum"), "{e}");
}

/// Where a Rust guest's stack ends and its statics begin: the initial value of the module's first
/// mutable i32 global (wasm-ld's `__stack_pointer`, stack first, growing down from here).
fn stack_top(wasm: &[u8]) -> u32 {
    fn leb(b: &[u8], i: &mut usize) -> u32 {
        let (mut r, mut s) = (0u32, 0);
        loop {
            let x = b[*i];
            *i += 1;
            r |= u32::from(x & 0x7f) << s;
            s += 7;
            if x < 0x80 {
                return r;
            }
        }
    }
    let mut i = 8;
    while i < wasm.len() {
        let id = wasm[i];
        i += 1;
        let n = leb(wasm, &mut i) as usize;
        if id == 6 {
            let mut j = i;
            let _count = leb(wasm, &mut j);
            // type i32 (0x7f), mutable (1), init i32.const (0x41) <leb>
            assert_eq!(&wasm[j..j + 3], &[0x7f, 1, 0x41], "first global is a mutable i32 const");
            j += 3;
            return leb(wasm, &mut j);
        }
        i += n;
    }
    panic!("no global section")
}

/// Bytes of guest memory (offsets into the snapshot) that changed from frame 299 to 300, outside the
/// bound slots and the scratch, in address order, and where the statics begin. A Rust guest's stack sits
/// below its statics, so the bytes below `stack_top` are leftover stack (dead between calls).
fn changed_bytes(sp: &Split) -> (Vec<usize>, u32) {
    let (g299, g300) = (&snapshot_guests(&sp.snap299).unwrap()[0], &snapshot_guests(&sp.snap300).unwrap()[0]);
    let (_, runner) = start(&PLAIN);
    let (_, slots) = runner.slots(0).unwrap();
    let scratch = runner.scratch(0).unwrap() as usize;
    let in_slot = |off: usize| {
        slots.iter().any(|&(p, cap)| off >= p as usize && off < p as usize + 4 * cap as usize)
            || (scratch..scratch + 64).contains(&off)
    };
    let lowest_static = stack_top(&fixture("boids.wasm").unwrap());
    let v = (0..g300.memory.len())
        .filter(|&o| !in_slot(o) && sp.snap299[g299.memory.start + o] != sp.snap300[g300.memory.start + o])
        .map(|o| g300.memory.start + o)
        .collect();
    (v, lowest_static)
}

/// The live byte: the median of those that changed in one frame among the statics (outside the stack,
/// the bound slots and the event scratch). Most of them are the flock's velocities.
fn live_byte(sp: &Split) -> usize {
    let (v, lowest_static) = changed_bytes(sp);
    let start = snapshot_guests(&sp.snap300).unwrap()[0].memory.start;
    let statics: Vec<usize> = v.into_iter().filter(|&o| o - start >= lowest_static as usize).collect();
    let at = statics[statics.len() / 2];
    assert!(at - start >= lowest_static as usize, "the live byte is among the statics");
    at
}

#[test]
fn control_e_one_byte_of_live_state_flipped_and_resealed_diverges() {
    let sp = split();
    let start = snapshot_guests(&sp.snap300).unwrap()[0].memory.start;
    let flip = |at: usize| {
        let mut edited = sp.snap300.clone();
        edited[at] ^= 0x01;
        reseal(&mut edited);
        let (pos, ..) = resume(&sp, Some(&edited)).unwrap();
        max_diff(&pos, &sp.whole.0)
    };
    let at = live_byte(&sp);
    let d = flip(at);
    // Observation the snapshot rests on: the stack is dead between calls. The lowest changed byte is
    // leftover stack from the last call; flipping it changes nothing.
    let (changed, lowest_static) = changed_bytes(&sp);
    let dead = changed[0];
    let dd = flip(dead);
    eprintln!(
        "{} bytes outside the slots and scratch changed in one frame; live byte at {:#x} (statics from {lowest_static:#x}; median of the changed statics) \
         flipped and resealed: max |Δ| = {d:e} m at 600; leftover-stack byte at {:#x} flipped: max |Δ| = {dd:e} m",
        changed.len(),
        at - start,
        dead - start
    );
    assert!(d > 0.0, "one bit of live state must show");
    assert!(dead - start < lowest_static as usize, "the lowest changed byte is below the statics (stack)");
    assert_eq!(dd, 0.0, "leftover stack is dead between calls");
}

#[test]
fn control_f_a_snapshot_into_a_different_module_is_refused() {
    let sp = split();
    let mut s = sp.at300.clone();
    // The same code plus one custom section (id 0, name "x"): runs the same, but is not the same module.
    let other = |u: &str| {
        let mut b = fixture(u)?;
        b.extend_from_slice(&[0, 2, 1, b'x']);
        Some(b)
    };
    let mut fresh = ScriptRunner::new(&s, DEFAULT_BUDGET, other);
    assert_eq!(fresh.running(), 1, "{:?}", fresh.receipt.lines);
    let e = fresh.restore(&sp.snap300).unwrap_err();
    eprintln!("restored into boids.wasm + one custom section: {e}");
    assert!(e.contains("different module"), "{e}");
    frames(&mut fresh, &mut s, 300, 301);
}

#[test]
fn writes_the_handoff_for_the_js_hosts() {
    let dir = std::path::PathBuf::from(
        std::env::var("X3D_S2_OUT").unwrap_or_else(|_| format!("{}/s2-handoff", env!("CARGO_TARGET_TMPDIR"))),
    );
    std::fs::create_dir_all(&dir).unwrap();
    // The whole run on tape, from the first call.
    let mut s = parse_str(&scene(&PLAIN)).unwrap();
    let mut rec = ScriptRunner::recording(&s, DEFAULT_BUDGET, fixture);
    let ms = frames(&mut rec, &mut s, 0, 600);
    let full = rec.take_tape().unwrap();
    // The snapshot at 300 and the tape after it.
    let sp = split();
    let mut s2 = sp.at300.clone();
    let mut fresh = ScriptRunner::new(&s2, DEFAULT_BUDGET, fixture);
    fresh.restore(&sp.snap300).unwrap();
    fresh.start_tape();
    frames(&mut fresh, &mut s2, 300, 600);
    let tail = fresh.take_tape().unwrap();
    let mut damaged = sp.snap300.clone();
    let mid = damaged.len() / 2;
    damaged[mid] ^= 0x01;
    let mut live = sp.snap300.clone();
    let at = live_byte(&sp);
    live[at] ^= 0x01;
    reseal(&mut live);
    let w = |name: &str, b: &[u8]| std::fs::write(dir.join(name), b).unwrap();
    w("boids.wasm", &fixture("boids.wasm").unwrap());
    w("full.tape", &full);
    w("s300.snap", &sp.snap300);
    w("tail.tape", &tail);
    w("s300-damaged.snap", &damaged);
    w("s300-live-flip.snap", &live);
    let meta = format!(
        "{{\"frames\": 600, \"boids\": {N}, \"rocks\": 6, \"snapshot_frame\": 300, \
          \"wasmi_median_frame_ms\": {:.3}, \"engine\": \"wasmi 1.1.0 (fuel metered)\"}}\n",
        median(ms)
    );
    w("meta.json", meta.as_bytes());
    eprintln!(
        "hand-off in {}: full.tape {} bytes, tail.tape {} bytes, s300.snap {} bytes",
        dir.display(),
        full.len(),
        tail.len(),
        sp.snap300.len()
    );
    assert!(full.len() > 1_000_000 && tail.len() > 500_000);
}
