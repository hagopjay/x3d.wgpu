//! A runner for the spec-model oracle of x3d-cpp (MIT, © 2026 Ben Sandbrook:
//! `scripts/spec_oracle.py`, `tests/spec_models/`), so x3d.wgpu's event model is checked
//! against the same executable readings of ISO/IEC 19775-1 that x3d-cpp is.
//!
//! It speaks the protocol of x3d-cpp's `x3d_scene_run`:
//!
//! ```text
//! spec_run SCENE SCENARIO        one run, the trace as JSON on stdout
//! spec_run --batch               one "SCENE" "SCENARIO" pair per stdin line, one JSON line back
//! ```
//!
//! A scenario is `fps`, `ticks`, `t0`, `watch Node.field` and `at T send Node.field VALUE` lines.
//! Tick k runs at t0 + k/fps after the sends due by then. The trace lists, per tick, each
//! event a watched field sent and each value it came to hold.
//!
//! What it does not do (each is reported as a runner error, never as silence):
//! render-feed and mesh snapshots, pointer/key/viewer actions, navigation, audio, Scripts.
//! Initial field values come from `Scene::initial_value`, the engine's own state at load. It
//! answers for behaviours (interpolators, TimeSensor, triggers, sensors), not for every field:
//! a watched field it cannot read is left out, and the oracle reports that as unread.
//!
//! Time: x3d-scene's clock starts at [`LOAD_TIME`] (1e9 s). A scenario's own time base
//! `t0` is moved onto it by adding `LOAD_TIME - t0` to authored and sent SFTime instants,
//! and taking it off again from the instants the scene sends. Durations are left alone.
//! Generated times lie on a 1/64 s grid, so the shift is exact in f64.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;
use std::io::{BufRead, Write as _};

use glam::{Quat, Vec2, Vec3, Vec4};
use x3d_scene::runtime::{LOAD_TIME, List, Pool, Value, field_name};

struct Scenario {
    fps: f64,
    ticks: i64,
    t0: f64,
    watch: Vec<String>,
    /// (time, "Node.field", value text)
    sends: Vec<(f64, String, String)>,
}

fn read_scenario(text: &str) -> Result<Scenario, String> {
    let mut sc = Scenario { fps: 60.0, ticks: 0, t0: 0.0, watch: Vec::new(), sends: Vec::new() };
    for (n, line) in text.lines().enumerate() {
        let line_no = n + 1;
        let mut words = line.split_whitespace();
        let Some(verb) = words.next() else { continue };
        let bad = |what: &str| format!("scenario line {line_no}: {what}");
        let num = |w: Option<&str>| w.and_then(|s| s.parse::<f64>().ok()).filter(|v| v.is_finite());
        match verb {
            v if v.starts_with('#') => {}
            "fps" => sc.fps = num(words.next()).filter(|f| *f > 0.0).ok_or_else(|| bad("fps"))?,
            "ticks" => sc.ticks = words.next().and_then(|s| s.parse().ok()).ok_or_else(|| bad("ticks"))?,
            "t0" => sc.t0 = num(words.next()).ok_or_else(|| bad("t0"))?,
            "watch" => sc.watch.push(words.next().filter(|s| s.contains('.')).ok_or_else(|| bad("watch"))?.into()),
            "at" => {
                let t = num(words.next()).ok_or_else(|| bad("at needs a time"))?;
                match words.next() {
                    Some("send") => {
                        let target = words.next().ok_or_else(|| bad("send needs Node.field"))?;
                        let rest: Vec<&str> = words.collect();
                        sc.sends.push((t, target.to_owned(), rest.join(" ")));
                    }
                    // Feeds, meshes, pointers, keys and the viewer are not wired yet.
                    Some(other) => return Err(bad(&format!("unsupported action '{other}' in x3d.wgpu's runner"))),
                    None => return Err(bad("at needs an action")),
                }
            }
            "navigation" | "audio" | "frozen" => {
                return Err(bad(&format!("unsupported directive '{verb}' in x3d.wgpu's runner")));
            }
            other => return Err(bad(&format!("unknown directive '{other}'"))),
        }
    }
    Ok(sc)
}

/// SFTime fields that hold instants (moved with the time base), as opposed to durations.
fn is_instant(field: &str) -> bool {
    let f = field_name(field);
    f == "time" || (f.ends_with("Time") && f != "elapsedTime")
}

/// The scene, with every SFTime instant attribute moved by `shift`, and every DEF the scenario
/// names given an event-graph node (`MetadataString name='sync'`), routed or not.
fn prepare_scene(types: &Types, xml: &str, defs: &BTreeSet<String>, shift: f64) -> String {
    // Unauthored instants take their UOM default (0): write it out, so it moves with the rest.
    let mut cur = xml.to_owned();
    if let Ok(doc) = roxmltree::Document::parse(xml) {
        let mut inserts: Vec<(usize, String)> = Vec::new();
        for n in doc.descendants().filter(roxmltree::Node::is_element) {
            let tag = n.tag_name().name();
            let mut add = String::new();
            for f in ["startTime", "stopTime", "pauseTime", "resumeTime"] {
                if n.attribute(f).is_none() && types.get(&(tag.to_owned(), f.to_owned())).is_some_and(|t| t == "SFTime")
                {
                    let _ = write!(add, " {f}=\"0\"");
                }
            }
            if !add.is_empty() {
                inserts.push((n.range().start + 1 + tag.len(), add));
            }
        }
        for (at, text) in inserts.into_iter().rev() {
            cur.insert_str(at, &text);
        }
    }
    for attr in ["startTime=\"", "stopTime=\"", "pauseTime=\"", "resumeTime=\""] {
        let mut moved = String::with_capacity(cur.len());
        let mut s = cur.as_str();
        while let Some(i) = s.find(attr) {
            let (head, tail) = s.split_at(i + attr.len());
            moved.push_str(head);
            let end = tail.find('"').unwrap_or(tail.len());
            match tail[..end].trim().parse::<f64>() {
                Ok(v) => moved.push_str(&fmt64(v + shift)),
                Err(_) => moved.push_str(&tail[..end]),
            }
            s = &tail[end..];
        }
        moved.push_str(s);
        cur = moved;
    }
    let names: Vec<String> = defs.iter().map(|d| format!("\"{d}\"")).collect();
    let sync = format!("<WorldInfo><MetadataString name='sync' value='{}'/></WorldInfo>\n  </Scene>", names.join(" "));
    cur.replacen("</Scene>", &sync, 1)
}

/// DEF name → element name, for typing sent values.
fn def_tags(xml: &str) -> HashMap<String, String> {
    let mut tags = HashMap::new();
    if let Ok(doc) = roxmltree::Document::parse(xml) {
        for n in doc.descendants().filter(roxmltree::Node::is_element) {
            if let Some(d) = n.attribute("DEF") {
                tags.insert(d.to_owned(), n.tag_name().name().to_owned());
            }
        }
    }
    tags
}

/// Field types by (node, field), from the X3D Unified Object Model (Web3D), whose concrete
/// nodes list every field, inherited ones too. Its path is `X3D_UOM`.
type Types = HashMap<(String, String), String>;

fn load_uom() -> Result<Types, String> {
    let path = std::env::var("X3D_UOM").map_err(|_| "set X3D_UOM to X3dUnifiedObjectModel-4.x.xml".to_owned())?;
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    let doc = roxmltree::Document::parse(&text).map_err(|e| format!("{path}: {e}"))?;
    let mut types = Types::new();
    for node in doc.descendants().filter(|n| n.has_tag_name("ConcreteNode")) {
        let Some(name) = node.attribute("name") else { continue };
        for f in node.descendants().filter(|n| n.has_tag_name("field")) {
            if let (Some(field), Some(ty)) = (f.attribute("name"), f.attribute("type")) {
                types.insert((name.to_owned(), field.to_owned()), ty.to_owned());
            }
        }
    }
    Ok(types)
}

fn field_type<'a>(types: &'a Types, tag: &str, field: &str) -> Option<&'a str> {
    let f = field_name(field);
    [field.to_owned(), f.to_owned(), format!("set_{f}"), format!("{f}_changed")]
        .iter()
        .find_map(|k| types.get(&(tag.to_owned(), k.clone())))
        .map(String::as_str)
}

/// MFString text: quoted items with \\ and \" escapes.
fn mf_strings(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut it = text.chars();
    while let Some(c) = it.next() {
        if c != '"' {
            continue;
        }
        let mut s = String::new();
        while let Some(c) = it.next() {
            match c {
                '\\' => s.extend(it.next()),
                '"' => break,
                c => s.push(c),
            }
        }
        out.push(s);
    }
    out
}

/// The value a scenario sends, typed by the UOM.
fn input_value(ty: &str, field: &str, text: &str, shift: f64, pool: &mut Pool) -> Result<Value, String> {
    let bad = || format!("{field} ({ty}): cannot read {text:?}");
    let words: Vec<&str> = text.split(|c: char| c.is_whitespace() || c == ',').filter(|w| !w.is_empty()).collect();
    let nums = || -> Result<Vec<f64>, String> { words.iter().map(|w| w.parse::<f64>().map_err(|_| bad())).collect() };
    let f32s = || -> Result<Vec<f32>, String> { Ok(nums()?.into_iter().map(|v| v as f32).collect()) };
    let bool_of = |w: &str| match w {
        "true" | "TRUE" => Ok(true),
        "false" | "FALSE" => Ok(false),
        _ => Err(bad()),
    };
    let exactly = |v: Vec<f32>, n: usize| if v.len() == n { Ok(v) } else { Err(bad()) };
    let groups = |v: Vec<f32>, n: usize| if v.len() % n == 0 { Ok(v) } else { Err(bad()) };
    let instant = is_instant(field);
    Ok(match ty {
        "SFBool" => Value::Bool(bool_of(words.first().ok_or_else(bad)?)?),
        "SFInt32" => Value::Int(words.first().and_then(|w| w.parse().ok()).ok_or_else(bad)?),
        "SFFloat" | "SFDouble" => Value::Float(exactly(f32s()?, 1)?[0]),
        "SFTime" => {
            let v = *nums()?.first().ok_or_else(bad)?;
            Value::Time(if instant { v + shift } else { v })
        }
        "SFVec2f" | "SFVec2d" => Value::Vec2(Vec2::from_slice(&exactly(f32s()?, 2)?)),
        "SFVec3f" | "SFColor" => Value::Vec3(Vec3::from_slice(&exactly(f32s()?, 3)?)),
        "SFVec3d" => {
            let v = nums()?;
            if v.len() != 3 {
                return Err(bad());
            }
            Value::Vec3d(glam::DVec3::new(v[0], v[1], v[2]))
        }
        "SFVec4f" | "SFVec4d" | "SFColorRGBA" => Value::Vec4(Vec4::from_slice(&exactly(f32s()?, 4)?)),
        "SFRotation" => Value::Rotation(axis_angle(&exactly(f32s()?, 4)?)),
        "SFString" => pool.string(text),
        "MFBool" => pool.list(List::Bool(words.iter().map(|w| bool_of(w)).collect::<Result<_, _>>()?)),
        "MFInt32" => {
            pool.list(List::Int(words.iter().map(|w| w.parse().map_err(|_| bad())).collect::<Result<_, _>>()?))
        }
        "MFFloat" => pool.list(List::Float(f32s()?)),
        // MFDouble keeps f64 (MetadataDouble stores it as a time list).
        "MFDouble" | "MFTime" => pool.list(List::Time(nums()?)),
        "MFVec2f" | "MFVec2d" => {
            pool.list(List::Vec2(groups(f32s()?, 2)?.chunks_exact(2).map(Vec2::from_slice).collect()))
        }
        "MFVec3f" | "MFColor" => {
            pool.list(List::Vec3(groups(f32s()?, 3)?.chunks_exact(3).map(Vec3::from_slice).collect()))
        }
        "MFVec4f" | "MFColorRGBA" => {
            pool.list(List::Vec4(groups(f32s()?, 4)?.chunks_exact(4).map(Vec4::from_slice).collect()))
        }
        "MFRotation" => pool.list(List::Rotation(groups(f32s()?, 4)?.chunks_exact(4).map(axis_angle).collect())),
        "MFString" => pool.list(List::Str(mf_strings(text))),
        other => return Err(format!("{field}: x3d.wgpu's runner cannot send {other} values")),
    })
}

fn axis_angle(v: &[f32]) -> Quat {
    let axis = Vec3::new(v[0], v[1], v[2]);
    if axis.length_squared() < 1e-20 { Quat::IDENTITY } else { Quat::from_axis_angle(axis.normalize(), v[3]) }
}

fn fmt32(v: f32) -> String {
    format!("{v}")
}
fn fmt64(v: f64) -> String {
    format!("{v}")
}
fn rotation_text(q: Quat) -> String {
    let (axis, angle) = q.normalize().to_axis_angle();
    format!("{} {} {} {}", fmt32(axis.x), fmt32(axis.y), fmt32(axis.z), fmt32(angle))
}

/// A value as x3d-cpp's runner writes it (XML attribute syntax).
fn value_text(field: &str, v: Value, shift: f64, pool: &Pool) -> String {
    let join = |it: Vec<String>| it.join(" ");
    match v {
        Value::Bool(b) => b.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) => fmt32(f),
        Value::Time(t) => fmt64(if is_instant(field) { t - shift } else { t }),
        Value::Vec2(a) => format!("{} {}", fmt32(a.x), fmt32(a.y)),
        Value::Vec3(a) => format!("{} {} {}", fmt32(a.x), fmt32(a.y), fmt32(a.z)),
        Value::Vec3d(a) => format!("{} {} {}", fmt64(a.x), fmt64(a.y), fmt64(a.z)),
        Value::Vec4(a) => format!("{} {} {} {}", fmt32(a.x), fmt32(a.y), fmt32(a.z), fmt32(a.w)),
        Value::Rotation(q) => rotation_text(q),
        Value::Str(_) => pool.text(v).unwrap_or_default().to_owned(),
        Value::List(_) => match pool.get(v) {
            Some(List::Bool(l)) => join(l.iter().map(ToString::to_string).collect()),
            Some(List::Int(l)) => join(l.iter().map(ToString::to_string).collect()),
            Some(List::Float(l)) => join(l.iter().map(|b| fmt32(*b)).collect()),
            Some(List::Time(l)) => join(l.iter().map(|b| fmt64(*b)).collect()),
            Some(List::Vec2(l)) => join(l.iter().map(|a| format!("{} {}", fmt32(a.x), fmt32(a.y))).collect()),
            Some(List::Vec3(l)) => {
                join(l.iter().map(|a| format!("{} {} {}", fmt32(a.x), fmt32(a.y), fmt32(a.z))).collect())
            }
            Some(List::Vec4(l)) => {
                join(l.iter().map(|a| format!("{} {} {} {}", fmt32(a.x), fmt32(a.y), fmt32(a.z), fmt32(a.w))).collect())
            }
            Some(List::Rotation(l)) => join(l.iter().map(|q| rotation_text(*q)).collect()),
            Some(List::Str(l)) => join(l.iter().map(|s| format!("\"{}\"", s.replace('"', "\\\""))).collect()),
            None => String::new(),
        },
    }
}

fn jstr(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn run(types: &Types, scene_path: &str, scenario_path: &str) -> Result<String, String> {
    let sc = read_scenario(&std::fs::read_to_string(scenario_path).map_err(|e| format!("{scenario_path}: {e}"))?)?;
    let xml = std::fs::read_to_string(scene_path).map_err(|e| format!("{scene_path}: {e}"))?;
    let shift = LOAD_TIME - sc.t0;
    let node_of = |spec: &str| spec.split_once('.').map(|(n, _)| n.to_owned()).unwrap_or_default();
    let defs: BTreeSet<String> = sc.watch.iter().chain(sc.sends.iter().map(|s| &s.1)).map(|s| node_of(s)).collect();
    let tags = def_tags(&xml);
    for d in &defs {
        if !tags.contains_key(d) {
            return Err(format!("watch or send names no node: {d}"));
        }
    }
    let prepared = prepare_scene(types, &xml, &defs, shift);
    // The scene's folder holds the files it Inlines.
    let dir = std::path::Path::new(scene_path).parent().unwrap_or(std::path::Path::new("."));
    let mut scene = x3d_scene::parse_str_in(&prepared, dir, &x3d_scene::LoadOptions::default())
        .map_err(|e| format!("load: {e}"))?;
    // The viewer is the scene's own view rig: at the bound Viewpoint, moved by binds (23.4.4).
    scene.drive_viewer();

    // Watched fields by (DEF, field in normal form) → the name the scenario watches.
    let mut watched: HashMap<(String, String), String> = HashMap::new();
    for w in &sc.watch {
        let (n, f) = w.split_once('.').unwrap();
        watched.insert((n.to_owned(), field_name(f).to_owned()), w.clone());
    }
    // Initial values: what the engine itself says each watched field holds at load
    // (`Scene::initial_value`); fields it keeps no state for are left out.
    let mut current: HashMap<String, String> = HashMap::new();
    let mut initial = Vec::new();
    for w in &sc.watch {
        let (n, f) = w.split_once('.').unwrap();
        if let Some(v) = scene.initial_value(n, f) {
            let text = value_text(f, v, shift, &scene.animation.pool);
            initial.push(format!("{}: {}", jstr(w), jstr(&text)));
            current.insert(w.clone(), text);
        }
    }

    let mut out = String::from("{\"scriptEngine\": false, \"scripts\": 0, \"physics\": false, ");
    let _ = write!(out, "\"routes\": {{\"bound\": {}, \"rejected\": 0}}, ", scene.animation.routes.len());
    let _ = write!(out, "\"initial\": {{{}}}, \"ticks\": [", initial.join(", "));
    let mut next = 0;
    for k in 0..sc.ticks {
        let rel = k as f64 / sc.fps;
        scene.animation.pool.lists.clear();
        let mut sends = Vec::new();
        while next < sc.sends.len() && sc.sends[next].0 <= rel + 1e-9 {
            let (_, target, text) = &sc.sends[next];
            let (n, f) = target.split_once('.').ok_or("send needs Node.field")?;
            let tag = tags.get(n).map(String::as_str).unwrap_or("");
            let ty = field_type(types, tag, f).ok_or_else(|| format!("{tag} has no field {f} in the UOM"))?;
            let v = input_value(ty, f, text, shift, &mut scene.animation.pool)?;
            sends.push((n.to_owned(), f.to_owned(), v));
            next += 1;
        }
        let (_, trace) = scene.step_traced(LOAD_TIME + rel, &sends, None);
        let mut events = Vec::new();
        let mut changes = Vec::new();
        for (def, field, v) in trace {
            let Some(name) = watched.get(&(def, field.clone())) else { continue };
            let text = value_text(&field, v, shift, &scene.animation.pool);
            events.push(format!("[{}, {}]", jstr(name), jstr(&text)));
            if current.get(name) != Some(&text) {
                current.insert(name.clone(), text.clone());
                changes.push(format!("[{}, {}]", jstr(name), jstr(&text)));
            }
        }
        // Fields no event touched may still have changed (a motion moving its joints): what an SAI
        // getValue reads now, where the engine keeps the state.
        for w in &sc.watch {
            if events.iter().any(|e| e.starts_with(&format!("[{}, ", jstr(w)))) {
                continue;
            }
            let (n, f) = w.split_once('.').unwrap();
            if let Some(v) = scene.initial_value(n, f) {
                let text = value_text(f, v, shift, &scene.animation.pool);
                if current.get(w) != Some(&text) {
                    current.insert(w.clone(), text.clone());
                    changes.push(format!("[{}, {}]", jstr(w), jstr(&text)));
                }
            }
        }
        let _ = write!(
            out,
            "{}{{\"tick\": {k}, \"t\": {rel:.6}, \"events\": [{}], \"changes\": [{}], \"delta\": [0, 0, 0, 0, 0, 0]}}",
            if k > 0 { ", " } else { "" },
            events.join(", "),
            changes.join(", ")
        );
    }
    if next < sc.sends.len() {
        return Err("an action is after the last tick".into());
    }
    out.push_str("]}");
    Ok(out)
}

/// One quoted path from a batch line, as std::quoted writes it.
fn quoted(s: &mut std::str::Chars) -> Option<String> {
    let mut it = s.skip_while(|c| c.is_whitespace());
    let first = it.next()?;
    let mut out = String::new();
    if first != '"' {
        out.push(first);
        for c in it.by_ref() {
            if c.is_whitespace() {
                break;
            }
            out.push(c);
        }
        return Some(out);
    }
    while let Some(c) = it.next() {
        match c {
            '\\' => out.push(it.next()?),
            '"' => return Some(out),
            c => out.push(c),
        }
    }
    None
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let types = match load_uom() {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    let types = &types;
    if args.first().map(String::as_str) == Some("--batch") {
        let stdin = std::io::stdin();
        let mut stdout = std::io::stdout();
        for line in stdin.lock().lines() {
            let Ok(line) = line else { break };
            let mut chars = line.chars();
            let reply = match (quoted(&mut chars), quoted(&mut chars)) {
                (Some(a), Some(b)) => match std::panic::catch_unwind(|| run(types, &a, &b)) {
                    Ok(Ok(r)) => format!("{{\"result\":{r}}}"),
                    Ok(Err(e)) => format!("{{\"status\":1,\"error\":{}}}", jstr(&e)),
                    Err(_) => "{\"status\":2,\"error\":\"the runner panicked\"}".to_owned(),
                },
                _ => "{\"status\":1,\"error\":\"expected a scene and a scenario path\"}".to_owned(),
            };
            let _ = writeln!(stdout, "{reply}");
            let _ = stdout.flush();
        }
        return;
    }
    let [scene, scenario] = args.as_slice() else {
        eprintln!("usage: spec_run SCENE SCENARIO | spec_run --batch");
        std::process::exit(2);
    };
    match run(types, scene, scenario) {
        Ok(r) => println!("{r}"),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}
