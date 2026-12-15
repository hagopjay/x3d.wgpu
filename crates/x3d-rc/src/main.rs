//! `x3drc-serve SCENE [options]`: load a scene, tick it at a fixed rate, and serve X3DRC 0.1 over
//! WebSocket, stdio or both (the options and exit codes of x3d-cpp's x3drc-serve).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use x3d_rc::engine::Engine;
use x3d_rc::policy::{Policy, Role};
use x3d_rc::server::{Core, Limits};
use x3d_rc::transport::{self, WsConfig};
use x3d_rc::uom::Uom;
use x3d_rc::world::World;

static STOP: AtomicBool = AtomicBool::new(false);
static TOGGLE: AtomicBool = AtomicBool::new(false);

extern "C" fn on_stop(_: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

extern "C" fn on_toggle(_: libc::c_int) {
    TOGGLE.store(true, Ordering::SeqCst);
}

const USAGE: &str = "usage: x3drc-serve SCENE [--policy FILE] [--listen HOST:PORT] [--allow-remote] [--stdio]
                   [--stdio-role ROLE] [--rate HZ] [--paused] [--audit FILE|-] [--console FILE]
                   [--limit NAME=VALUE]... [--uom FILE]
The object model comes from --uom or X3D_UOM (X3dUnifiedObjectModel-4.x.xml).";

fn usage_error(msg: &str) -> ! {
    eprintln!("x3drc-serve: {msg}\n{USAGE}");
    std::process::exit(2);
}

struct Options {
    scene: String,
    policy: Option<String>,
    listen: Option<String>,
    allow_remote: bool,
    stdio: bool,
    stdio_role: Option<Role>,
    rate: f64,
    paused: bool,
    audit: Option<String>,
    console: Option<String>,
    limits: Limits,
    uom: Option<String>,
}

fn options() -> Options {
    let mut args = std::env::args().skip(1);
    let mut o = Options {
        scene: String::new(),
        policy: None,
        listen: None,
        allow_remote: false,
        stdio: false,
        stdio_role: None,
        rate: 60.0,
        paused: false,
        audit: None,
        console: None,
        limits: Limits::default(),
        uom: std::env::var("X3D_UOM").ok(),
    };
    let value = |args: &mut dyn Iterator<Item = String>, name: &str| {
        args.next().unwrap_or_else(|| usage_error(&format!("{name} needs a value")))
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "-h" | "--help" => {
                eprintln!("{USAGE}");
                std::process::exit(2);
            }
            "--policy" => o.policy = Some(value(&mut args, &a)),
            "--listen" => o.listen = Some(value(&mut args, &a)),
            "--allow-remote" => o.allow_remote = true,
            "--stdio" => o.stdio = true,
            "--stdio-role" => {
                let r = value(&mut args, &a);
                o.stdio_role = Some(Role::parse(&r).unwrap_or_else(|| usage_error(&format!("no role {r}"))));
            }
            "--rate" => {
                let r = value(&mut args, &a);
                let hz: f64 = r.parse().unwrap_or(f64::NAN);
                if !(0.001..=1000.0).contains(&hz) {
                    usage_error(&format!("--rate {r}: a number from 0.001 to 1000"));
                }
                o.rate = hz;
            }
            "--paused" => o.paused = true,
            "--audit" => o.audit = Some(value(&mut args, &a)),
            "--console" => o.console = Some(value(&mut args, &a)),
            "--uom" => o.uom = Some(value(&mut args, &a)),
            "--limit" => {
                let kv = value(&mut args, &a);
                let (k, v) = kv.split_once('=').unwrap_or_else(|| usage_error("--limit NAME=VALUE"));
                if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                    usage_error(&format!("--limit {kv}: a non-negative decimal integer"));
                }
                let n: u64 = v.parse().unwrap_or_else(|_| usage_error(&format!("--limit {kv}")));
                o.limits.set(k, n).unwrap_or_else(|e| usage_error(&e));
            }
            s if s.starts_with('-') => usage_error(&format!("unknown option {s}")),
            s if o.scene.is_empty() => o.scene = s.to_owned(),
            s => usage_error(&format!("unexpected argument {s}")),
        }
    }
    if o.scene.is_empty() {
        usage_error("no scene");
    }
    if o.listen.is_none() && !o.stdio {
        usage_error("give --listen, --stdio or both");
    }
    o
}

fn main() {
    let o = options();
    let uom_path = o.uom.clone().unwrap_or_else(|| usage_error("set X3D_UOM or --uom to the X3D object model"));
    let uom =
        Uom::from_xml(&std::fs::read_to_string(&uom_path).unwrap_or_else(|e| usage_error(&format!("{uom_path}: {e}"))))
            .unwrap_or_else(|e| usage_error(&format!("{uom_path}: {e}")));
    let xml = std::fs::read_to_string(&o.scene).unwrap_or_else(|e| {
        eprintln!("x3drc-serve: {}: {e}", o.scene);
        std::process::exit(1);
    });
    let mut world = World::from_xml(&uom, &xml).unwrap_or_else(|e| {
        eprintln!("x3drc-serve: {}: {e}", o.scene);
        std::process::exit(1);
    });
    let policy = match &o.policy {
        None => Policy::default(),
        Some(p) => {
            let text = std::fs::read_to_string(p).unwrap_or_else(|e| usage_error(&format!("{p}: {e}")));
            Policy::parse(&text, &uom, &world).unwrap_or_else(|e| usage_error(&e))
        }
    };
    let mut engine = Engine::load(&xml, &world).unwrap_or_else(|e| {
        eprintln!("x3drc-serve: {}: {e}", o.scene);
        std::process::exit(1);
    });
    engine.seed_outputs(&mut world);
    let console = o.console.as_ref().map(|c| std::fs::read(c).unwrap_or_else(|e| usage_error(&format!("{c}: {e}"))));
    let stdio_role = o.stdio_role.or(policy.stdio).unwrap_or(Role::Operator);
    let ws_cfg = WsConfig {
        hosts: policy.hosts.clone(),
        origins: policy.origins.clone(),
        tokens: policy.tokens.clone(),
        bound: String::new(),
        console,
        max_message_bytes: o.limits.max_message_bytes,
        max_inbound_bytes: o.limits.max_inbound_bytes,
        max_sessions: o.limits.max_sessions,
        sessions: Default::default(),
    };
    let mut core = Core::new(world, engine, policy, o.limits.clone(), o.paused);
    match o.audit.as_deref() {
        None => {}
        Some("-") => core.set_audit(Box::new(Prefixed(std::io::stderr()))),
        Some(f) => {
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(f)
                .unwrap_or_else(|e| usage_error(&format!("{f}: {e}")));
            core.set_audit(Box::new(file));
        }
    }
    let ws_cfg = WsConfig { sessions: core.session_slots.clone(), ..ws_cfg };
    let (tx, rx) = mpsc::channel();
    if let Some(addr) = &o.listen {
        let host = addr.rsplit_once(':').map_or(addr.as_str(), |(h, _)| h).trim_matches(['[', ']']);
        let loopback = matches!(host, "127.0.0.1" | "localhost" | "::1");
        if !loopback && !o.allow_remote {
            usage_error(&format!("--listen {addr}: not a loopback address (add --allow-remote behind a TLS proxy)"));
        }
        match transport::listen(addr, ws_cfg, tx.clone()) {
            Ok(local) => {
                let shown =
                    if local.is_ipv6() { format!("[{}]:{}", local.ip(), local.port()) } else { local.to_string() };
                eprintln!("listening on ws://{shown}/x3drc");
                if o.console.is_some() {
                    eprintln!("console at http://{shown}/");
                }
            }
            Err(e) => {
                eprintln!("x3drc-serve: --listen {addr}: {e}");
                std::process::exit(1);
            }
        }
    }
    if o.stdio {
        transport::stdio(stdio_role, o.limits.max_message_bytes, tx.clone());
    }
    unsafe {
        libc::signal(libc::SIGINT, on_stop as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_stop as *const () as libc::sighandler_t);
        libc::signal(libc::SIGUSR1, on_toggle as *const () as libc::sighandler_t);
    }
    let period = Duration::from_secs_f64(1.0 / o.rate);
    let mut scene_time = 0.0f64;
    let mut last_wall = Instant::now();
    let mut next = Instant::now();
    loop {
        let now = Instant::now();
        let wait = if core.paused {
            Duration::from_millis(20)
        } else {
            next.saturating_duration_since(now).min(Duration::from_millis(20))
        };
        match rx.recv_timeout(wait) {
            Ok(ev) => {
                core.handle(ev);
                while let Ok(ev) = rx.try_recv() {
                    core.handle(ev);
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        if STOP.load(Ordering::SeqCst) || (o.stdio && core.stdio_exit) {
            break;
        }
        if TOGGLE.swap(false, Ordering::SeqCst) {
            core.paused = !core.paused;
            last_wall = Instant::now();
            next = last_wall;
        }
        core.housekeeping();
        let now = Instant::now();
        if !core.paused && now >= next {
            scene_time += now.duration_since(last_wall).as_secs_f64();
            last_wall = now;
            core.tick(scene_time);
            next += period;
            if next < now {
                next = now + period; // late: no catch-up ticks
            }
        }
    }
    // Let writers flush what is queued.
    std::thread::sleep(Duration::from_millis(50));
    std::process::exit(0);
}

/// The audit log on stderr, each line prefixed `x3drc `.
struct Prefixed<W>(W);

impl<W: std::io::Write> std::io::Write for Prefixed<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let text = String::from_utf8_lossy(buf);
        for line in text.split_inclusive('\n') {
            if !line.trim().is_empty() {
                self.0.write_all(b"x3drc ")?;
            }
            self.0.write_all(line.as_bytes())?;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}
