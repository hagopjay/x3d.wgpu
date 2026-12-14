//! Bake the robotics-hub demo bundle from one URDF.
//!
//! ```sh
//! cargo run --release -p x3d-robotics --example robot_hub -- \
//!     panda.urdf franka_description=path/to/franka_description web/robotics/data
//! ```
//!
//! Writes, from the single `RobotModel`:
//! - `hub.x3d`: the X3D hub (semantic metadata, live bindings, standard actuators,
//!   collision x-ray switch, studio stage);
//! - `robot.usda`: the same robot as a UsdPhysics articulation;
//! - `roundtrip.urdf`: URDF regenerated from `hub.x3d` alone;
//! - `trajectory.json`: a pick-and-place choreography planned with this crate's IK,
//!   per-sample statics, Jacobian ellipsoid, and a ROS JointState stream with injected
//!   faults run through `JointStateAdapter`;
//! - `reach.bin`: Monte-Carlo reachability (x y z manipulability, f32);
//! - `analysis.json`: tables for the page, Rosetta snippets and the witness ledger.
//!
//! Panda-specific choreography constants are at the top; everything else reads the model.

use std::{collections::BTreeMap, fs, path::PathBuf, time::Instant};

use glam::{DQuat, DVec3};
use serde_json::{Value, json};
use x3d_robotics::{
    FileAssetResolver, JointState, JointStateAdapter, JointStateConfig, Pose, RobotModel, SurfaceStyle,
    X3dExportOptions,
    dynamics::{Payload, Tip, manipulability, symmetric_eigen},
    usd::{UsdExportOptions, axis_alignment},
    x3d::{drive_def, joint_motion_def, usd_identifier},
};

const TIP_LINK: &str = "fer_hand_tcp";
const FINGER: &str = "fer_finger_joint1";
const RATE: f64 = 60.0;
const CUBE: f64 = 0.05;
const CUBE_MASS: f64 = 0.35;
const PICK: [f64; 3] = [0.56, -0.28, CUBE / 2.0];
const PLACE: [f64; 3] = [0.46, 0.34, CUBE / 2.0];
const HOVER: f64 = 0.24;
const G: DVec3 = DVec3::new(0.0, 0.0, -9.81);

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [urdf_path, package, out_dir] = args.as_slice() else {
        return Err("usage: robot_hub <robot.urdf> <package>=<root> <out-dir>".into());
    };
    let (package_name, package_root) = package.split_once('=').ok_or("package must be name=root")?;
    let out = PathBuf::from(out_dir);
    fs::create_dir_all(&out)?;
    let urdf_text = fs::read_to_string(urdf_path)?;
    let started = Instant::now();
    let model = RobotModel::parse(&urdf_text)?;
    let base_dir = PathBuf::from(urdf_path).parent().map(PathBuf::from).unwrap_or_default();
    let resolver = FileAssetResolver::new(base_dir).with_package_root(package_name, package_root);
    let home = panda_home(&model);

    // 1. The hub and the round trip. Franka's named materials get physically based looks;
    //    the URDF colours stay in the metadata untouched.
    let mut options = X3dExportOptions::default();
    let paint = |base: [f32; 3], metallic: f32, roughness: f32, emissive: [f32; 3]| SurfaceStyle {
        base_color: glam::Vec3::from_array(base),
        metallic,
        roughness,
        emissive: glam::Vec3::from_array(emissive),
    };
    for (name, look) in [
        ("franka_white", paint([0.93, 0.935, 0.94], 0.0, 0.32, [0.0; 3])),
        ("franka_pearl", paint([0.84, 0.86, 0.875], 0.05, 0.28, [0.0; 3])),
        ("franka_graphite", paint([0.075, 0.08, 0.09], 0.35, 0.42, [0.0; 3])),
        ("franka_led_red", paint([1.0, 0.18, 0.12], 0.0, 0.3, [1.0, 0.12, 0.06])),
        ("franka_led_green", paint([0.2, 1.0, 0.45], 0.0, 0.3, [0.1, 1.0, 0.35])),
    ] {
        options.style.material_overrides.insert(name.into(), look);
    }
    options.style.show_joint_axes = false;
    let hub = model.to_x3d(&home, &options)?;
    let from_hub = RobotModel::from_x3d(&hub)?;
    let urdf_again = from_hub.to_urdf();
    let reparsed = RobotModel::parse(&urdf_again)?;
    let round_trip_exact = from_hub == model && reparsed == model;
    let hub_again = reparsed.to_x3d(&home, &options)?;
    fs::write(out.join("hub.x3d"), &hub)?;
    fs::write(out.join("roundtrip.urdf"), &urdf_again)?;

    // 2. USD.
    let usda = model.to_usda(&home, &UsdExportOptions::default(), Some(&resolver))?;
    fs::write(out.join("robot.usda"), &usda)?;

    // 3. Choreography.
    let tip = Tip { link: TIP_LINK.into(), offset: DVec3::ZERO };
    let names: Vec<String> = model.actuated_joint_names().map(str::to_owned).collect();
    let plan = plan(&model, &tip, &home, &names)?;

    // 4. Per-sample statics, Jacobian, and the X3D event-graph witness.
    let mut scene = x3d_scene::parse_str(&hub)?;
    let mut actuator_worst = 0.0_f64;
    let mut rows = Vec::with_capacity(plan.samples.len());
    let lim: Vec<(f64, f64, f64, f64)> = names
        .iter()
        .map(|n| {
            let j = model.joint(n).unwrap();
            (j.limit.lower.unwrap(), j.limit.upper.unwrap(), j.limit.velocity.unwrap(), j.limit.effort.unwrap())
        })
        .collect();
    let basis = x3d_robotics::CoordinateFrame::UrdfZUpToX3dYUp.matrix().as_dmat4();
    for (i, s) in plan.samples.iter().enumerate() {
        let pose = to_pose(&names, &s.q);
        let payload: Vec<Payload> = if s.carrying {
            vec![Payload { link: TIP_LINK.into(), offset: DVec3::ZERO, mass: CUBE_MASS }]
        } else {
            Vec::new()
        };
        let st = model.static_state(&pose, G, &payload)?;
        let (tp, tq) = model.tip_pose(&pose, &tip)?;
        let (_, cols) = model.jacobian(&pose, &tip)?;
        let arm_cols: Vec<[f64; 6]> = cols[..7].to_vec();
        let (w, axes, lengths) = manipulability(&arm_cols);
        if i % 3 == 0 {
            for (n, q) in names.iter().zip(&s.q) {
                let (lo, hi) = actuator_range(&model, n);
                let f = ((q - lo) / (hi - lo)) as f32;
                scene.inject(&drive_def(n), "set_fraction", x3d_scene::runtime::Value::Float(f), i as f64 / RATE);
            }
            scene.update_worlds();
            let fk = model.forward(&pose)?;
            for j in model.joints().iter().filter(|j| j.kind.is_scalar()) {
                if let Some(x3d_scene::runtime::AnimNode::Target(x3d_scene::runtime::Target::Transform {
                    nodes, ..
                })) = scene.anim_node(&joint_motion_def(&j.name))
                {
                    let got = scene.nodes[nodes[0] as usize].world.as_dmat4();
                    let want = basis * fk[&j.child].matrix().as_dmat4();
                    actuator_worst = actuator_worst.max((got.w_axis - want.w_axis).truncate().length());
                }
            }
        }
        let cube = cube_pose(&plan, i, tp, tq);
        rows.push(json!({
            "tau": names.iter().map(|n| r4(st.holding[n])).collect::<Vec<_>>(),
            "tcp": [r5(tp.x), r5(tp.y), r5(tp.z), r5(tq.x), r5(tq.y), r5(tq.z), r5(tq.w)],
            "com": [r5(st.com.x), r5(st.com.y), r5(st.com.z)],
            "w": r6(w),
            "ell": axes.iter().flat_map(|a| [r4(a.x), r4(a.y), r4(a.z)]).chain(lengths.iter().map(|l| r5(*l))).collect::<Vec<_>>(),
            "cube": cube,
        }));
    }

    // 5. ROS JointState stream, measured = command delayed 2 samples + noise, with faults.
    let stream = stream(&model, &names, &plan, &tip)?;

    // 6. Reachability.
    let reach = reach(&model, &names, &tip, 24_000)?;
    fs::write(out.join("reach.bin"), reach.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;

    // 7. Velocity and effort audit.
    let mut v_ratio = 0.0_f64;
    for w in plan.samples.windows(2) {
        for (k, (a, b)) in w[0].q.iter().zip(&w[1].q).enumerate() {
            v_ratio = v_ratio.max(((b - a) * RATE).abs() / lim[k].2);
        }
    }
    let effort_ratio = rows
        .iter()
        .flat_map(|r| {
            r["tau"]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
                .map(|(k, t)| t.as_f64().unwrap().abs() / lim[k].3)
                .collect::<Vec<_>>()
        })
        .fold(0.0_f64, f64::max);

    let trajectory = json!({
        "rate": RATE,
        "names": names,
        "phases": plan.phases,
        "t": plan.samples.iter().map(|s| r4(s.t)).collect::<Vec<_>>(),
        "q": plan.samples.iter().map(|s| s.q.iter().map(|v| r6(*v)).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "carry": plan.samples.iter().map(|s| u8::from(s.carrying)).collect::<Vec<_>>(),
        "rows": rows,
        "stream": stream.json,
        "cube": {"size": CUBE, "mass": CUBE_MASS, "pick": PICK, "place": PLACE},
    });
    fs::write(out.join("trajectory.json"), serde_json::to_string(&trajectory)?)?;

    // 8. Tables, Rosetta and the witness ledger.
    let analysis = analysis(&model, &urdf_text, &hub, &usda, &names, &home)?;
    let ledger = json!({
        "round_trip_exact": round_trip_exact,
        "round_trip_fixed_point": hub == hub_again,
        "hub_bytes": hub.len(),
        "usda_bytes": usda.len(),
        "urdf_bytes": urdf_text.len(),
        "carried": {
            "links": model.links().len(),
            "joints": model.joints().len(),
            "actuated": names.len(),
            "mimic": model.joints().iter().filter(|j| j.mimic.is_some()).count(),
            "inertials": model.links().values().filter(|l| l.inertial.is_some()).count(),
            "visuals": model.links().values().map(|l| l.visuals.len()).sum::<usize>(),
            "collisions": model.links().values().map(|l| l.collisions.len()).sum::<usize>(),
            "dynamics": model.joints().iter().filter(|j| j.dynamics.is_some()).count(),
            "safety": model.joints().iter().filter(|j| j.safety.is_some()).count(),
            "extensions": model.extensions().len()
                + model.joints().iter().map(|j| j.extensions.len()).sum::<usize>()
                + model.links().values().map(|l| l.extensions.len()).sum::<usize>(),
        },
        "x3d_actuator_residual_m": actuator_worst,
        "ik_worst_position_m": plan.ik_worst.0,
        "ik_worst_orientation_rad": plan.ik_worst.1,
        "velocity_peak_ratio": v_ratio,
        "effort_peak_ratio": effort_ratio,
        "stream": stream.summary,
        "samples": plan.samples.len(),
        "bake_seconds": started.elapsed().as_secs_f64(),
    });
    let mut analysis = analysis;
    analysis["ledger"] = ledger;
    fs::write(out.join("analysis.json"), serde_json::to_string_pretty(&analysis)?)?;
    eprintln!("{}", serde_json::to_string_pretty(&analysis["ledger"])?);
    Ok(())
}

fn r4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}
fn r5(v: f64) -> f64 {
    (v * 1e5).round() / 1e5
}
fn r6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

fn to_pose(names: &[String], q: &[f64]) -> Pose {
    Pose::new(names.iter().cloned().zip(q.iter().copied()))
}

fn actuator_range(model: &RobotModel, name: &str) -> (f64, f64) {
    let j = model.joint(name).unwrap();
    (j.limit.lower.unwrap(), j.limit.upper.unwrap())
}

/// Franka's "ready" pose, fingers open.
fn panda_home(model: &RobotModel) -> Pose {
    let mut pose = model.home_pose();
    for (n, v) in [
        ("fer_joint1", 0.0),
        ("fer_joint2", -0.785),
        ("fer_joint3", 0.0),
        ("fer_joint4", -2.356),
        ("fer_joint5", 0.0),
        ("fer_joint6", 1.571),
        ("fer_joint7", 0.785),
        (FINGER, 0.04),
    ] {
        pose.positions.insert(n.into(), v);
    }
    pose
}

struct Sample {
    t: f64,
    q: Vec<f64>,
    carrying: bool,
}

struct Plan {
    samples: Vec<Sample>,
    phases: Vec<Value>,
    ik_worst: (f64, f64),
    grasp: (usize, usize),
}

fn min_jerk(s: f64) -> f64 {
    let s = s.clamp(0.0, 1.0);
    s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
}

fn plan(model: &RobotModel, tip: &Tip, home: &Pose, names: &[String]) -> Res<Plan> {
    let vmax: Vec<f64> = names.iter().map(|n| model.joint(n).unwrap().limit.velocity.unwrap()).collect();
    let q_of = |p: &Pose| names.iter().map(|n| p.positions[n]).collect::<Vec<f64>>();
    let mut q = q_of(home);
    let (_, down) = model.tip_pose(home, tip)?;
    let rot = |yaw: f64| (DQuat::from_rotation_z(yaw) * down).normalize();
    let mut samples = vec![Sample { t: 0.0, q: q.clone(), carrying: false }];
    let mut phases = Vec::new();
    let mut ik_worst = (0.0_f64, 0.0_f64);
    let mut carrying: bool;
    let mut grasp = (0, 0);
    let finger = names.iter().position(|n| n == FINGER).unwrap();
    let dt = 1.0 / RATE;

    let push_phase = |phases: &mut Vec<Value>, name: &str, note: &str, t0: f64, t1: f64| {
        phases.push(json!({"name": name, "note": note, "t0": r4(t0), "t1": r4(t1)}));
    };

    // Helpers that append samples.
    let ik = |q: &[f64], p: DVec3, r: DQuat, rest: &[f64], worst: &mut (f64, f64)| -> Res<Vec<f64>> {
        let res = model.solve_ik(tip, (p, Some(r)), &to_pose(names, q), &to_pose(names, rest))?;
        worst.0 = worst.0.max(res.position_error);
        worst.1 = worst.1.max(res.orientation_error);
        Ok(names.iter().map(|n| res.pose.positions[n]).collect())
    };
    let joint_move = |samples: &mut Vec<Sample>, q: &mut Vec<f64>, to: &[f64], carrying: bool| {
        let t_need =
            q.iter().zip(to).zip(&vmax).map(|((a, b), v)| 1.875 * (b - a).abs() / (0.45 * v)).fold(1.0_f64, f64::max);
        let n = (t_need * RATE).ceil() as usize;
        let start = q.clone();
        let t0 = samples.last().unwrap().t;
        for k in 1..=n {
            let s = min_jerk(k as f64 / n as f64);
            let qk: Vec<f64> = start.iter().zip(to).map(|(a, b)| a + (b - a) * s).collect();
            samples.push(Sample { t: t0 + k as f64 * dt, q: qk, carrying });
        }
        *q = to.to_vec();
    };

    let hover_pick = DVec3::new(PICK[0], PICK[1], HOVER);
    let grasp_pick = DVec3::new(PICK[0], PICK[1], PICK[2]);
    let hover_place = DVec3::new(PLACE[0], PLACE[1], HOVER);
    let grasp_place = DVec3::new(PLACE[0], PLACE[1], PLACE[2]);
    let rest = q.clone();
    let yaw_place = std::f64::consts::FRAC_PI_2;

    let line = |samples: &mut Vec<Sample>,
                q: &mut Vec<f64>,
                from: DVec3,
                to: DVec3,
                r: DQuat,
                carrying: bool,
                worst: &mut (f64, f64)|
     -> Res<()> {
        let n = ((from.distance(to) / 0.09) * RATE).ceil().max(RATE * 0.8) as usize;
        let t0 = samples.last().unwrap().t;
        for k in 1..=n {
            let s = min_jerk(k as f64 / n as f64);
            let p = from.lerp(to, s);
            let mut qk = ik(q, p, r, &rest, worst)?;
            qk[finger] = q[finger];
            *q = qk.clone();
            samples.push(Sample { t: t0 + k as f64 * dt, q: qk, carrying });
        }
        Ok(())
    };
    let gripper = |samples: &mut Vec<Sample>, q: &mut Vec<f64>, width: f64, carrying: bool| {
        let n = (0.7 * RATE) as usize;
        let t0 = samples.last().unwrap().t;
        let start = q[finger];
        for k in 1..=n {
            q[finger] = start + (width - start) * min_jerk(k as f64 / n as f64);
            samples.push(Sample { t: t0 + k as f64 * dt, q: q.clone(), carrying });
        }
    };
    let hold = |samples: &mut Vec<Sample>, q: &[f64], secs: f64, carrying: bool| {
        let t0 = samples.last().unwrap().t;
        for k in 1..=(secs * RATE) as usize {
            samples.push(Sample { t: t0 + k as f64 * dt, q: q.to_vec(), carrying });
        }
    };
    let now = |samples: &Vec<Sample>| samples.last().unwrap().t;

    hold(&mut samples, &q, 0.8, false);
    let t0 = now(&samples);
    let mut target = ik(&q, hover_pick, rot(0.0), &rest, &mut ik_worst)?;
    target[finger] = 0.04;
    joint_move(&mut samples, &mut q, &target, false);
    push_phase(&mut phases, "approach", "joint-space min-jerk to the hover pose (IK)", t0, now(&samples));
    let t0 = now(&samples);
    line(&mut samples, &mut q, hover_pick, grasp_pick, rot(0.0), false, &mut ik_worst)?;
    push_phase(&mut phases, "descend", "Cartesian straight line, IK every frame", t0, now(&samples));
    let t0 = now(&samples);
    gripper(&mut samples, &mut q, CUBE / 2.0 - 0.0005, false);
    grasp.0 = samples.len() - 1;
    carrying = true;
    push_phase(&mut phases, "grasp", "fingers close; finger 2 is a URDF mimic", t0, now(&samples));
    let t0 = now(&samples);
    line(&mut samples, &mut q, grasp_pick, hover_pick, rot(0.0), carrying, &mut ik_worst)?;
    push_phase(&mut phases, "lift", "payload 0.35 kg now on the TCP: holding torques jump", t0, now(&samples));
    let t0 = now(&samples);
    let mut target = ik(&q, hover_place, rot(yaw_place), &rest, &mut ik_worst)?;
    target[finger] = q[finger];
    joint_move(&mut samples, &mut q, &target, carrying);
    push_phase(&mut phases, "transfer", "joint-space move with a 90° wrist turn", t0, now(&samples));
    let t0 = now(&samples);
    line(&mut samples, &mut q, hover_place, grasp_place, rot(yaw_place), carrying, &mut ik_worst)?;
    push_phase(&mut phases, "place", "Cartesian descent", t0, now(&samples));
    let t0 = now(&samples);
    carrying = false;
    grasp.1 = samples.len();
    gripper(&mut samples, &mut q, 0.04, carrying);
    push_phase(&mut phases, "release", "fingers open", t0, now(&samples));
    let t0 = now(&samples);
    line(&mut samples, &mut q, grasp_place, hover_place, rot(yaw_place), carrying, &mut ik_worst)?;
    push_phase(&mut phases, "retract", "Cartesian ascent", t0, now(&samples));

    // Self-motion: the TCP holds still while the elbow swings through the null space.
    let t0 = now(&samples);
    let n = (6.0 * RATE) as usize;
    let anchor = q.clone();
    for k in 1..=n {
        let s = k as f64 / n as f64;
        let mut rest_k = anchor.clone();
        rest_k[0] += 1.1 * (std::f64::consts::TAU * s).sin();
        rest_k[2] += -1.3 * (std::f64::consts::TAU * s).sin();
        let mut qk = q.clone();
        for _ in 0..3 {
            qk = ik(&qk, hover_place, rot(yaw_place), &rest_k, &mut ik_worst)?;
        }
        qk[finger] = q[finger];
        q = qk.clone();
        samples.push(Sample { t: t0 + k as f64 / RATE, q: qk, carrying });
    }
    push_phase(&mut phases, "null-space", "7-DoF redundancy: elbow sweeps, TCP fixed", t0, now(&samples));
    let t0 = now(&samples);
    let home_q = q_of(home);
    joint_move(&mut samples, &mut q, &home_q, false);
    hold(&mut samples, &q, 1.0, false);
    push_phase(&mut phases, "home", "back to ready", t0, now(&samples));
    Ok(Plan { samples, phases, ik_worst, grasp })
}

fn cube_pose(plan: &Plan, i: usize, tp: DVec3, tq: DQuat) -> Vec<f64> {
    if i < plan.grasp.0 {
        return vec![
            PICK[0],
            PICK[1],
            PICK[2],
            0.0,
            0.0,
            (std::f64::consts::FRAC_PI_8 / 2.0).sin(),
            (std::f64::consts::FRAC_PI_8 / 2.0).cos(),
        ];
    }
    if i < plan.grasp.1 {
        return vec![r5(tp.x), r5(tp.y), r5(tp.z), r5(tq.x), r5(tq.y), r5(tq.z), r5(tq.w)];
    }
    // Left where it was released.
    let s = &plan.samples[plan.grasp.1 - 1];
    let _ = s;
    vec![PLACE[0], PLACE[1], PLACE[2], 0.0, 0.0, 0.0, 1.0]
}

struct Stream {
    json: Value,
    summary: Value,
}

/// A deterministic LCG with Box-Muller, so the bake is reproducible.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn gauss(&mut self) -> f64 {
        let (u, v) = (self.next().max(1e-12), self.next());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

fn stream(model: &RobotModel, names: &[String], plan: &Plan, tip: &Tip) -> Res<Stream> {
    let mut rng = Rng(0x5eed_cafe);
    let mut msgs: Vec<(usize, &'static str, JointState)> = Vec::new();
    let all_names: Vec<String> = names.iter().cloned().chain(std::iter::once("fer_finger_joint2".to_owned())).collect();
    for i in 0..plan.samples.len() {
        let src = &plan.samples[i.saturating_sub(2)];
        let mut position: Vec<f64> = src.q.iter().map(|v| v + 2.0e-4 * rng.gauss()).collect();
        position.push(src.q[names.iter().position(|n| n == FINGER).unwrap()]);
        let mut msg = JointState {
            stamp_ns: (plan.samples[i].t * 1e9) as i64 + 1_000_000_000,
            frame_id: "fer_link0".into(),
            name: all_names.clone(),
            position,
            velocity: Vec::new(),
            effort: Vec::new(),
        };
        let mut kind = "nominal";
        if i % 15 == 7 {
            msg.name.push("base/wheel_left".into());
            msg.position.push(rng.next());
            kind = "foreign-joint";
        }
        match i {
            _ if i % 97 == 50 => continue,
            300 | 777 => {
                msg.position[3] = f64::NAN;
                kind = "nan";
            }
            520 => {
                msg.position.pop();
                kind = "length-mismatch";
            }
            640 | 1210 => {
                msg.position[3] = 0.4;
                kind = "over-limit";
            }
            905 => {
                msg.name[1] = msg.name[0].clone();
                kind = "duplicate-name";
            }
            _ => {}
        }
        msgs.push((i, kind, msg));
    }
    // Out-of-order arrivals: swap three neighbouring pairs.
    for at in [400, 1000, 1500] {
        if at + 1 < msgs.len() {
            msgs.swap(at, at + 1);
            msgs[at + 1].1 = "late";
        }
    }
    // The strict default for comparison, and the tolerant configuration the twin replays.
    let mut strict = JointStateAdapter::default();
    let mut strict_verdicts: BTreeMap<String, usize> = BTreeMap::new();
    let mut adapter =
        JointStateAdapter::new(JointStateConfig { limit_tolerance: 1.0e-3, ..JointStateConfig::default() });
    let mut clamped = 0usize;
    let mut verdicts: BTreeMap<String, usize> = BTreeMap::new();
    let mut events = Vec::new();
    let mut measured = vec![Vec::<f64>::new(); plan.samples.len()];
    let mut drift = vec![0.0_f64; plan.samples.len()];
    let mut arrivals = msgs.iter().peekable();
    for (i, s) in plan.samples.iter().enumerate() {
        while let Some((sample, kind, msg)) = arrivals.next_if(|(sample, _, _)| *sample <= i) {
            let strict_class = match strict.ingest(msg.clone(), model) {
                Ok(report) if report.stale => "dropped-stale",
                Ok(_) => "accepted",
                Err(_) => "rejected",
            };
            *strict_verdicts.entry(strict_class.to_owned()).or_default() += 1;
            let verdict = match adapter.ingest(msg.clone(), model) {
                Ok(report) if report.stale => "dropped-stale".to_owned(),
                Ok(report) if !report.clamped.is_empty() => {
                    clamped += 1;
                    "accepted".to_owned()
                }
                Ok(report) if report.ignored_unknown > 0 => format!("accepted (ignored {})", report.ignored_unknown),
                Ok(_) => "accepted".to_owned(),
                Err(e) => format!("rejected: {e}"),
            };
            let class = verdict.split([':', ' ']).next().unwrap_or("").to_owned();
            *verdicts.entry(class.clone()).or_default() += 1;
            if *kind != "nominal" && *kind != "foreign-joint" || class != "accepted" {
                events.push(json!({"i": sample, "at": i, "kind": kind, "verdict": verdict}));
            }
        }
        let held = adapter.latest().map(|l| l.pose.clone()).unwrap_or_default();
        measured[i] =
            names.iter().enumerate().map(|(k, n)| r6(held.positions.get(n).copied().unwrap_or(s.q[k]))).collect();
        let a = model.tip_pose(&to_pose(names, &s.q), tip)?.0;
        let b = model.tip_pose(&to_pose(names, &measured[i]), tip)?.0;
        drift[i] = r4((a - b).length() * 1000.0);
    }
    let dropped = plan.samples.len() - msgs.len();
    let summary = json!({
        "messages": msgs.len(),
        "dropped_in_transit": dropped,
        "verdicts": verdicts,
        "clamped_within_tolerance": clamped,
        "tolerance": 1.0e-3,
        "strict_default_verdicts": strict_verdicts,
        "faults_injected": events.iter().filter(|e| e["kind"] != "nominal" && e["kind"] != "foreign-joint").count(),
        "drift_mm_max": drift.iter().copied().fold(0.0_f64, f64::max),
        "drift_mm_mean": drift.iter().sum::<f64>() / drift.len() as f64,
    });
    Ok(Stream { json: json!({"measured": measured, "drift_mm": drift, "events": events}), summary })
}

fn reach(model: &RobotModel, names: &[String], tip: &Tip, n: usize) -> Res<Vec<f32>> {
    let mut rng = Rng(0x00c0_ffee);
    let mut out = Vec::with_capacity(n * 4);
    let limits: Vec<(f64, f64)> = names.iter().map(|n| actuator_range(model, n)).collect();
    for _ in 0..n {
        let q: Vec<f64> = limits.iter().map(|(lo, hi)| lo + (hi - lo) * rng.next()).collect();
        let pose = to_pose(names, &q);
        let (p, _) = model.tip_pose(&pose, tip)?;
        let (_, cols) = model.jacobian(&pose, tip)?;
        let (w, _, _) = manipulability(&cols[..7]);
        out.extend([p.x as f32, p.y as f32, p.z as f32, w as f32]);
    }
    Ok(out)
}

/// Find `<tag name="name" …>…</tag>` in URDF text.
fn urdf_snippet(text: &str, tag: &str, name: &str) -> String {
    let open = format!("<{tag} name=\"{name}\"");
    let Some(a) = text.find(&open) else { return String::new() };
    let close = format!("</{tag}>");
    let b = text[a..].find(&close).map_or(text.len(), |b| a + b + close.len());
    text[a..b].to_owned()
}

/// The MetadataSet for a joint/link in the hub.
fn x3d_snippet(hub: &str, set: &str, key: &str, name: &str) -> String {
    let needle = format!("name='{key}' value='\"{name}\"'");
    let Some(at) = hub.find(&needle) else { return String::new() };
    let open = format!("<MetadataSet containerField='metadata' name='{set}'>");
    let a = hub[..at].rfind(&open).unwrap_or(at);
    // The set closes at the first </MetadataSet> at depth 0.
    let mut depth = 0;
    let mut i = a;
    while let Some(off) = hub[i..].find("MetadataSet") {
        let j = i + off;
        if hub[..j].ends_with("</") {
            depth -= 1;
            if depth == 0 {
                return hub[a..j + "MetadataSet>".len()].to_owned();
            }
        } else if hub[..j].ends_with('<') {
            depth += 1;
        }
        i = j + 1;
    }
    hub[a..].chars().take(800).collect()
}

/// A prim block `def … "id"` with its braces.
fn usda_snippet(usda: &str, kind_hint: &str, id: &str) -> String {
    let needle = format!("\"{id}\"");
    let Some(at) = usda.match_indices(&needle).map(|(i, _)| i).find(|&i| {
        usda[..i].rsplit('\n').next().is_some_and(|l| l.trim_start().starts_with("def") && l.contains(kind_hint))
    }) else {
        return String::new();
    };
    let start = usda[..at].rfind('\n').map_or(0, |i| i + 1);
    let mut depth = 0;
    for (k, ch) in usda[start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    let text = &usda[start..start + k + 1];
                    // Keep meshes out of the snippet.
                    return text
                        .lines()
                        .filter(|l| !l.contains("points = [") && !l.contains("faceVertex"))
                        .collect::<Vec<_>>()
                        .join("\n");
                }
            }
            _ => {}
        }
    }
    String::new()
}

fn analysis(model: &RobotModel, urdf: &str, hub: &str, usda: &str, names: &[String], home: &Pose) -> Res<Value> {
    let fk = model.forward(home)?;
    let joints: Vec<Value> = model
        .joints()
        .iter()
        .map(|j| {
            let (token, align) = axis_alignment(j.axis);
            let o = j.origin;
            json!({
                "name": j.name,
                "type": j.kind.urdf_name(),
                "parent": j.parent,
                "child": j.child,
                "origin": [o.translation.x, o.translation.y, o.translation.z, o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w],
                "axis": j.axis.to_array(),
                "lower": j.limit.lower, "upper": j.limit.upper,
                "effort": j.limit.effort, "velocity": j.limit.velocity,
                "mimic": j.mimic.as_ref().map(|m| json!({"joint": m.joint, "multiplier": m.multiplier, "offset": m.offset})),
                "dynamics": j.dynamics.as_ref().map(|d| json!({"damping": d.damping, "friction": d.friction, "extra": d.extra})),
                "safety": j.safety.as_ref().map(|s| json!({"soft_lower": s.soft_lower_limit, "soft_upper": s.soft_upper_limit})),
                "actuated": names.contains(&j.name),
                "x3d": {"motion": if j.kind.is_scalar() { Some(joint_motion_def(&j.name)) } else { None },
                         "drive": if names.contains(&j.name) { Some(drive_def(&j.name)) } else { None }},
                "usd": {"prim": format!("/{}/joints/{}", usd_identifier(model.name()), usd_identifier(&j.name)),
                         "axis_token": token, "align": [align.x, align.y, align.z, align.w]},
                "rosetta": {
                    "urdf": urdf_snippet(urdf, "joint", &j.name),
                    "x3d": x3d_snippet(hub, "org.x3d.robotics.joint", "urdf.joint_name", &j.name),
                    "usd": usda_snippet(usda, "Joint", &usd_identifier(&j.name)),
                },
            })
        })
        .collect();
    let links: Vec<Value> = model
        .links_in_tree_order()
        .into_iter()
        .map(|name| {
            let l = model.link(name).unwrap();
            let inertial = l.inertial.as_ref().map(|i| {
                let t = i.inertia;
                let tensor = glam::DMat3::from_cols_array(&[t.ixx, t.ixy, t.ixz, t.ixy, t.iyy, t.iyz, t.ixz, t.iyz, t.izz]);
                let (diag, axes) = symmetric_eigen(tensor);
                let c = i.origin.translation;
                json!({"mass": i.mass, "com": [c.x, c.y, c.z],
                       "origin_rot": [i.origin.rotation.x, i.origin.rotation.y, i.origin.rotation.z, i.origin.rotation.w],
                       "principal": diag, "axes": axes.iter().map(|a| [a.x, a.y, a.z]).collect::<Vec<_>>()})
            });
            let h = fk[name];
            json!({
                "name": name,
                "inertial": inertial,
                "visuals": l.visuals.len(),
                "collisions": l.collisions.len(),
                "home": [h.translation.x, h.translation.y, h.translation.z],
                "rosetta": {
                    "urdf": urdf_snippet(urdf, "link", name),
                    "x3d": x3d_snippet(hub, "org.x3d.robotics.link", "urdf.link_name", name),
                    "usd": usda_snippet(usda, "Xform", &usd_identifier(name)),
                },
            })
        })
        .collect();
    Ok(json!({
        "robot": model.name(),
        "schema": x3d_robotics::x3d::SCHEMA,
        "root": model.root(),
        "tip": TIP_LINK,
        "joints": joints,
        "links": links,
        "home": names.iter().map(|n| home.positions[n]).collect::<Vec<_>>(),
        "total_mass": model.links().values().filter_map(|l| l.inertial.as_ref()).map(|i| i.mass).sum::<f64>(),
    }))
}
