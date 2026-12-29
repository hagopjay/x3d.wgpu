//! The interactive window.
//!
//! 🦀 **winit's model.** You hand winit an object that implements
//! [`ApplicationHandler`]; it calls your methods as events arrive
//! (`resumed`, `window_event`, `user_event`…). Our [`App`] keeps an
//! `Option<State>`: `None` until the OS gives us a window.
//!
//! 🦀 **Threads.** A small watcher thread polls file modification times and
//! wakes the event loop through an [`EventLoopProxy`] when the scene or the
//! shader changes on disk. The list of watched files lives in an
//! `Arc<Mutex<…>>`, shared between the two threads.
//!
//! Controls are listed in [`HELP`].

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};
use x3d_scene::navigate::{Mode, Steer, Walker};
use x3d_scene::{LoadOptions, Scene};

use crate::budget::Profile;
use crate::camera::OrbitCamera;
use crate::gpu::{Backend, Gpu};
use crate::headless::{Offscreen, camera_for};
use crate::renderer::{ColorMode, RenderSettings, Renderer, ToneMap};

pub const HELP: &str = "\
mouse  left-drag orbit · right/middle-drag pan · wheel zoom · drop a .x3d file to open it
1-7    view: lit · normals · depth · base colour · lighting only · facing (green front / red back) · uv
V      next view (cycles 1-7 and the debug views)
Tab    next Viewpoint      F  frame everything    R  reset to the first Viewpoint
W      wireframe           H  headlight on/off    C  colour mode (display ↔ linear)
B      back-face culling   L  lines               P  points
+ / -  exposure             [ / ]  thinner/thicker lines and points    Space  pause/run animation
T      tone map (off · ACES · AgX)   G  bloom (glow)   O  sun shadows   I  order-independent transparency
S      save screenshot     F5 reload              Esc quit
N      navigation: examine · walk · fly (arrows move and turn, PgUp/PgDn fly up/down, drag to look)
X      truth mode: the path tracer, live (samples pile up while the camera rests; X again rebuilds it)
Z      truth mode denoiser on/off
(a scene with a KeySensor or StringSensor gets every key but Esc)";

/// A window key as an X3D KeySensor / StringSensor key.
fn scene_key(key: &Key) -> Option<x3d_scene::envsense::Key> {
    use x3d_scene::envsense::Key as K;
    Some(match key {
        Key::Character(c) => K::Char(c.chars().next()?),
        Key::Named(n) => match n {
            NamedKey::Space => K::Char(' '),
            NamedKey::Enter => K::Enter,
            NamedKey::Backspace => K::Backspace,
            NamedKey::Shift => K::Shift,
            NamedKey::Control => K::Control,
            NamedKey::Alt => K::Alt,
            NamedKey::Home => K::Action(K::HOME),
            NamedKey::End => K::Action(K::END),
            NamedKey::PageUp => K::Action(K::PGUP),
            NamedKey::PageDown => K::Action(K::PGDN),
            NamedKey::ArrowUp => K::Action(K::UP),
            NamedKey::ArrowDown => K::Action(K::DOWN),
            NamedKey::ArrowLeft => K::Action(K::LEFT),
            NamedKey::ArrowRight => K::Action(K::RIGHT),
            NamedKey::F1 => K::Action(1),
            NamedKey::F2 => K::Action(2),
            NamedKey::F3 => K::Action(3),
            NamedKey::F4 => K::Action(4),
            NamedKey::F5 => K::Action(5),
            NamedKey::F6 => K::Action(6),
            NamedKey::F7 => K::Action(7),
            NamedKey::F8 => K::Action(8),
            NamedKey::F9 => K::Action(9),
            NamedKey::F10 => K::Action(10),
            NamedKey::F11 => K::Action(11),
            NamedKey::F12 => K::Action(12),
            _ => return None,
        },
        _ => return None,
    })
}

#[derive(Debug, Clone)]
pub struct ViewerOptions {
    pub scene: PathBuf,
    /// Load the WGSL from this file (and hot-reload it) instead of the built-in copy.
    pub shader: Option<PathBuf>,
    pub backend: Backend,
    pub profile: Profile,
    pub msaa: u32,
    pub size: (u32, u32),
    pub settings: RenderSettings,
    pub load: LoadOptions,
    /// For CI / screenshots: save a PNG here after `exit_after` frames and quit.
    pub screenshot: Option<PathBuf>,
    pub exit_after: Option<u32>,
    /// Start in truth mode (the live path tracer).
    pub truth: bool,
}

#[derive(Debug)]
enum UserEvent {
    FileChanged(PathBuf),
}

/// Open the window and run until it closes.
pub fn run(opts: ViewerOptions) -> Result<()> {
    let scene =
        x3d_scene::load_with(&opts.scene, &opts.load).with_context(|| format!("loading {}", opts.scene.display()))?;
    print_report(&opts.scene, &scene);
    println!("{HELP}");

    let event_loop = EventLoop::<UserEvent>::with_user_event().build()?;
    // Wait for events instead of spinning: the GPU only works when something changes.
    event_loop.set_control_flow(ControlFlow::Wait);

    let watched =
        Arc::new(Mutex::new(std::iter::once(opts.scene.clone()).chain(opts.shader.clone()).collect::<Vec<_>>()));
    spawn_watcher(Arc::clone(&watched), event_loop.create_proxy());

    let mut app = App { opts, scene, watched, state: None, failure: None, physics: None, scripts: None, dis: None };
    event_loop.run_app(&mut app)?;
    // 🦀 Errors inside callbacks can't be returned through winit, so we
    // park the first one and return it here.
    app.failure.map_or(Ok(()), Err)
}

fn print_report(path: &Path, scene: &Scene) {
    println!("── {} ──\n{}", path.display(), scene.report);
}

/// Poll modification times; tell the event loop when a file changes.
fn spawn_watcher(paths: Arc<Mutex<Vec<PathBuf>>>, proxy: EventLoopProxy<UserEvent>) {
    let mtime = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    std::thread::Builder::new()
        .name("file watcher".into())
        .spawn(move || {
            let mut last: Vec<(PathBuf, Option<SystemTime>)> = Vec::new();
            loop {
                std::thread::sleep(Duration::from_millis(250));
                // 🦀 Hold the lock only long enough to copy the list.
                let now: Vec<PathBuf> = paths.lock().expect("watch list lock").clone();
                for p in now {
                    let t = mtime(&p);
                    match last.iter_mut().find(|(q, _)| *q == p) {
                        Some((_, old)) if *old != t => {
                            *old = t;
                            // An error means the event loop is gone: stop watching.
                            if proxy.send_event(UserEvent::FileChanged(p.clone())).is_err() {
                                return;
                            }
                        }
                        Some(_) => {}
                        None => last.push((p, t)),
                    }
                }
            }
        })
        .expect("spawn watcher thread");
}

struct App {
    opts: ViewerOptions,
    scene: Scene,
    watched: Arc<Mutex<Vec<PathBuf>>>,
    state: Option<State>,
    failure: Option<anyhow::Error>,
    /// Rigid body physics for the scene, built on the first frame.
    physics: Option<x3d_physics::Physics>,
    /// The scene's Scripts, loaded on the first frame.
    scripts: Option<crate::scripts::Scripts>,
    /// UDP for the scene's DIS nodes, opened on the first frame.
    dis: Option<crate::disnet::DisNet>,
}

/// Everything that exists only while we have a window.
struct State {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Gpu,
    renderer: Renderer,
    camera: OrbitCamera,
    /// A transition to a Viewpoint an event bound, in progress (the scene's view rig leads it).
    glide: crate::headless::Glide,
    settings: RenderSettings,
    viewpoint: usize,
    input: Input,
    frames: u32,
    title_updated: Instant,
    last_cpu_ms: f32,
    shader_error: bool,
    /// Animation clock: seconds of scene time, and whether it's running.
    clock: Clock,
    /// Truth mode (X): the path tracer instead of the rasterizer.
    truth: Option<Truth>,
    denoise: bool,
}

/// The live path tracer: the scene as it was when truth mode started, re-traced whenever the view changes.
struct Truth {
    tracer: crate::pathtrace::PathTracer,
    blit: crate::pathtrace::Blit,
    /// What the samples so far were taken with: a change starts over.
    taken: Option<(glam::Mat4, crate::pathtrace::TruthOptions)>,
    scene_headlight: bool,
    /// Samples per frame, adapted to keep the window responsive.
    per_frame: u32,
    last: Instant,
}

/// Samples per pixel after which the live view stops tracing (the picture has converged).
const TRUTH_MAX_SPP: u32 = 4096;

impl Truth {
    /// `Err` says why this scene cannot be traced on this GPU (it does not fit, or there is no compute).
    fn new(
        gpu: &Gpu,
        scene: &Scene,
        camera: &OrbitCamera,
        format: wgpu::TextureFormat,
        window: (u32, u32),
    ) -> Result<Self, String> {
        if !gpu.budget.gpu_cull {
            return Err(format!("truth mode needs compute shaders, which {} does not offer", gpu.describe()));
        }
        let size = crate::pathtrace::live_size(&gpu.device, window);
        let tracer = crate::pathtrace::PathTracer::new(&gpu.device, &gpu.queue, scene, camera.eye(), size)?;
        Ok(Self {
            tracer,
            blit: crate::pathtrace::Blit::new(&gpu.device, format),
            taken: None,
            scene_headlight: scene.headlight,
            per_frame: 1,
            last: Instant::now(),
        })
    }
}

/// 🦀 A tiny state machine: running from an instant, or paused at a time.
#[derive(Debug, Clone, Copy)]
enum Clock {
    Running { since: Instant, offset: f64 },
    Paused { at: f64 },
}

impl Clock {
    fn now(self) -> f64 {
        match self {
            Self::Running { since, offset } => offset + since.elapsed().as_secs_f64(),
            Self::Paused { at } => at,
        }
    }
    fn toggle(self) -> Self {
        match self {
            Self::Running { .. } => Self::Paused { at: self.now() },
            Self::Paused { at } => Self::Running { since: Instant::now(), offset: at },
        }
    }
}

#[derive(Default)]
struct Input {
    cursor: Option<(f64, f64)>,
    orbiting: bool,
    panning: bool,
    /// The left button went down on a pointing-device sensor: drags go to it, not to the camera.
    sensing: bool,
    /// Where the left button went down: a release close by is a click (an Anchor follows its link).
    pressed_at: Option<(f64, f64)>,
    /// What the window title says about the Anchor under the cursor ("" for none).
    hover: String,
    /// WALK / FLY navigation: the first-person viewer, the keys held, when it last moved, and
    /// the camera it last set (another one means Tab or R moved the camera: start from there).
    walker: Option<Walker>,
    steer: Steer,
    stepped_at: Option<Instant>,
    walk_camera: Option<OrbitCamera>,
}

/// The orbit camera that shows what a walker sees.
fn walk_camera(cam: &OrbitCamera, w: &Walker) -> OrbitCamera {
    OrbitCamera { target: w.eye + w.forward(), distance: 1.0, yaw: w.yaw, pitch: -w.pitch, roll: 0.0, ..*cam }
}

/// Held keys that steer a walker: (forward, turn, up) for the key.
fn steer_of(key: &Key) -> Option<(f32, f32, f32)> {
    match key {
        Key::Named(NamedKey::ArrowUp) => Some((1.0, 0.0, 0.0)),
        Key::Named(NamedKey::ArrowDown) => Some((-1.0, 0.0, 0.0)),
        Key::Named(NamedKey::ArrowLeft) => Some((0.0, 1.0, 0.0)),
        Key::Named(NamedKey::ArrowRight) => Some((0.0, -1.0, 0.0)),
        Key::Named(NamedKey::PageUp) => Some((0.0, 0.0, 1.0)),
        Key::Named(NamedKey::PageDown) => Some((0.0, 0.0, -1.0)),
        _ => None,
    }
}

/// The Anchor under the cursor, if any.
fn anchor_under(s: &State, scene: &Scene) -> Option<x3d_scene::Anchor> {
    let (x, y) = s.input.cursor?;
    let (w, h) = (s.config.width as f32, s.config.height as f32);
    let (origin, dir) = s.camera.pixel_ray(x as f32, y as f32, w, h);
    scene.anchor_at(origin, dir).cloned()
}

/// Hand a web link to the system's browser.
fn open_in_browser(url: &str) {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        println!("Anchor: {url} (not a web page; not opened)");
        return;
    }
    let spawned = if cfg!(target_os = "windows") {
        std::process::Command::new("cmd").args(["/C", "start", "", url]).spawn()
    } else if cfg!(target_os = "macos") {
        std::process::Command::new("open").arg(url).spawn()
    } else {
        std::process::Command::new("xdg-open").arg(url).spawn()
    };
    match spawned {
        Ok(_) => println!("Anchor: opening {url}"),
        Err(e) => println!("Anchor: {url} (could not start a browser: {e})"),
    }
}

/// Send a pointer event at the cursor to the scene's sensors; true if a sensor took it.
fn point(s: &mut State, scene: &mut Scene, kind: x3d_scene::pointer::PointerKind) -> bool {
    let Some((x, y)) = s.input.cursor else { return false };
    if !scene.has_pointer_sensors() {
        return false;
    }
    let (w, h) = (s.config.width as f32, s.config.height as f32);
    let (origin, dir) = s.camera.pixel_ray(x as f32, y as f32, w, h);
    let p = scene.pointer(origin, dir, kind, s.clock.now());
    if p.changes.any() {
        s.renderer.update(scene, &p.changes);
        s.window.request_redraw();
    }
    p.captured
}

impl App {
    fn init(&mut self, event_loop: &ActiveEventLoop) -> Result<State> {
        let attrs = Window::default_attributes()
            .with_title("x3d-view")
            .with_inner_size(PhysicalSize::new(self.opts.size.0, self.opts.size.1));
        let window = Arc::new(event_loop.create_window(attrs)?);

        // 🦀 The surface borrows the window. Giving it an `Arc<Window>` (an
        // owned handle) makes it `Surface<'static>`: no lifetime to juggle.
        let instance = crate::gpu::make_instance(self.opts.backend);
        let surface = instance.create_surface(Arc::clone(&window))?;
        let gpu = pollster::block_on(Gpu::new(instance, self.opts.backend, self.opts.profile, Some(&surface)))?;
        log::info!("GPU: {}", gpu.describe());
        println!("GPU: {}", gpu.describe());

        let caps = surface.get_capabilities(&gpu.adapter);
        // Prefer a non-sRGB format: our shader writes display-ready values.
        // (Renderer handles sRGB formats too, by decoding before the write.)
        let Some(&first) = caps.formats.first() else {
            anyhow::bail!("this surface offers no formats on {} (is the window on another GPU?)", gpu.describe());
        };
        let format = caps.formats.iter().copied().find(|f| !f.is_srgb()).unwrap_or(first);
        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: Default::default(),
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&gpu.device, &config);

        let mut renderer = Renderer::new(&gpu, format, self.opts.msaa);
        let mut shader_error = false;
        if let Some(path) = &self.opts.shader {
            shader_error = load_shader(&mut renderer, path).is_err();
        }
        // The scene runs NavigationInfo transitions; the camera follows them (follow_viewpoint).
        self.scene.drive_viewer();
        self.scene.advance(0.0);
        renderer.set_scene(&self.scene);
        let camera = camera_for(&self.scene, None);
        let mode = self.scene.navigation.mode();
        let walker = (mode != Mode::Examine).then(|| Walker::new(camera.eye(), camera.forward(), mode));
        let truth = if self.opts.truth {
            Truth::new(&gpu, &self.scene, &camera, format, (config.width, config.height))
                .map_err(|why| eprintln!("--truth ignored: {why}"))
                .ok()
        } else {
            None
        };
        Ok(State {
            window,
            surface,
            config,
            gpu,
            renderer,
            camera,
            glide: None,
            settings: self.opts.settings,
            viewpoint: 0,
            input: Input { walker, ..Input::default() },
            frames: 0,
            title_updated: Instant::now() - Duration::from_secs(1),
            last_cpu_ms: 0.0,
            shader_error,
            clock: Clock::Running { since: Instant::now(), offset: 0.0 },
            truth,
            denoise: true,
        })
    }

    /// Follow an Anchor's first link this viewer can: a Viewpoint here, another X3D file (and a Viewpoint
    /// in it), or a web page in the system's browser.
    fn follow(&mut self, anchor: &x3d_scene::Anchor) {
        use x3d_scene::Link;
        if !anchor.description.is_empty() {
            println!("Anchor: {}", anchor.description);
        }
        let bind = |app: &mut Self, name: &str| {
            let Some(i) = app.scene.viewpoint_named(name) else {
                println!("Anchor: no viewpoint #{name}");
                return;
            };
            if let Some(s) = &mut app.state {
                s.viewpoint = i;
                s.camera = camera_for(&app.scene, Some(i));
                s.window.request_redraw();
            }
            app.scene.bind_viewpoint(i);
        };
        match anchor.links.first() {
            Some(Link::Viewpoint(name)) => bind(self, name),
            Some(Link::File { path, viewpoint }) => {
                let path = path.clone();
                if !path.is_file() {
                    println!("Anchor: {} not found", path.display());
                    return;
                }
                self.reload_scene(&path);
                if let Some(v) = viewpoint {
                    bind(self, v);
                }
            }
            Some(Link::Web(url)) => open_in_browser(url),
            None => println!("Anchor without a url"),
        }
    }

    fn reload_scene(&mut self, path: &Path) {
        match x3d_scene::load_with(path, &self.opts.load) {
            Ok(mut scene) => {
                print_report(path, &scene);
                scene.drive_viewer();
                if let Some(s) = &mut self.state {
                    s.glide = None;
                    scene.advance(s.clock.now());
                    s.renderer.set_scene(&scene);
                    if s.truth.is_some() {
                        let window = (s.config.width, s.config.height);
                        s.truth = Truth::new(&s.gpu, &scene, &s.camera, s.config.format, window)
                            .map_err(|why| eprintln!("truth mode off: {why}"))
                            .ok();
                    }
                    if path != self.opts.scene {
                        // A different file: start from its own viewpoint.
                        s.camera = camera_for(&scene, None);
                        s.viewpoint = 0;
                    }
                    s.window.request_redraw();
                }
                self.scene = scene;
                self.physics = None;
                self.scripts = None;
                self.dis = None;
                if path != self.opts.scene {
                    let mut w = self.watched.lock().expect("watch list lock");
                    w.retain(|p| *p != self.opts.scene);
                    w.push(path.to_owned());
                    self.opts.scene = path.to_owned();
                }
            }
            // Keep showing the old scene; just say what's wrong.
            Err(e) => eprintln!("⚠ {}: {e:#}", path.display()),
        }
    }

    fn key(&mut self, key: &Key, event_loop: &ActiveEventLoop) {
        let Some(s) = &mut self.state else { return };
        let views = crate::renderer::DebugView::ALL;
        match key {
            Key::Named(NamedKey::Escape) => event_loop.exit(),
            Key::Named(NamedKey::Tab) => {
                let n = self.scene.viewpoints.len();
                // The next one offered (a ViewpointGroup can hide its viewpoints from the user).
                let next = (1..=n).map(|k| (s.viewpoint + k) % n.max(1)).find(|&i| self.scene.viewpoints[i].displayed);
                if let Some(next) = next {
                    s.viewpoint = next;
                    s.camera = camera_for(&self.scene, Some(s.viewpoint));
                    // Like a browser: binding a viewpoint fires its bindTime events.
                    self.scene.bind_viewpoint(s.viewpoint);
                    let vp = &self.scene.viewpoints[s.viewpoint];
                    println!("viewpoint {}: {}", s.viewpoint, vp.description);
                }
            }
            Key::Named(NamedKey::Space) => {
                s.clock = s.clock.toggle();
                println!("animation {}", if matches!(s.clock, Clock::Paused { .. }) { "paused" } else { "running" });
            }
            Key::Named(NamedKey::F5) => {
                let path = self.opts.scene.clone();
                self.reload_scene(&path);
                return;
            }
            Key::Character(c) => match c.to_lowercase().as_str() {
                d @ ("1" | "2" | "3" | "4" | "5" | "6" | "7") => {
                    let i: usize = d.parse().expect("a digit");
                    s.settings.view = views[i - 1];
                }
                "v" => s.settings.view = s.settings.view.next(),
                "w" => {
                    if s.renderer.supports_wireframe() {
                        s.settings.wireframe = !s.settings.wireframe;
                    } else {
                        println!("this GPU has no POLYGON_MODE_LINE: wireframe unavailable");
                    }
                }
                "h" => {
                    let on = s.settings.headlight.unwrap_or(self.scene.headlight);
                    s.settings.headlight = Some(!on);
                }
                "]" => s.settings.line_scale *= 1.25,
                "[" => s.settings.line_scale = (s.settings.line_scale / 1.25).max(0.25),
                "+" | "=" => s.settings.exposure *= 1.25,
                "-" => s.settings.exposure /= 1.25,
                "c" => {
                    s.settings.color_mode = match s.settings.color_mode {
                        ColorMode::Display => ColorMode::Linear,
                        ColorMode::Linear => ColorMode::Display,
                    };
                }
                "b" => s.settings.cull_back_faces = !s.settings.cull_back_faces,
                "t" => s.settings.tone_map = s.settings.tone_map.next(),
                "g" => s.settings.bloom = if s.settings.bloom > 0.0 { 0.0 } else { 0.15 },
                "o" => s.settings.shadows = !s.settings.shadows,
                "i" => s.settings.oit = !s.settings.oit,
                "l" => s.settings.show_lines = !s.settings.show_lines,
                "p" => s.settings.show_points = !s.settings.show_points,
                "f" => s.camera = OrbitCamera::framing(self.scene.bounds()),
                "x" => {
                    if s.truth.is_some() {
                        s.truth = None;
                        println!("truth mode off");
                    } else {
                        let window = (s.config.width, s.config.height);
                        match Truth::new(&s.gpu, &self.scene, &s.camera, s.config.format, window) {
                            Ok(t) => {
                                println!("truth mode: path tracing at {}×{}", t.tracer.size().0, t.tracer.size().1);
                                s.truth = Some(t);
                            }
                            Err(why) => println!("{why}"),
                        }
                    }
                }
                "z" => {
                    s.denoise = !s.denoise;
                    println!("truth mode denoiser {}", if s.denoise { "on" } else { "off" });
                }
                "n" => {
                    // Examine, then walk, then fly, then examine again.
                    let next = match s.input.walker.map(|w| w.mode) {
                        None => Some(Mode::Walk),
                        Some(Mode::Walk) => Some(Mode::Fly),
                        Some(_) => None,
                    };
                    s.input.walker = next.map(|m| Walker::new(s.camera.eye(), s.camera.forward(), m));
                    s.input.walk_camera = None;
                    s.input.steer = Steer::default();
                    let name = match next {
                        None => "examine",
                        Some(Mode::Walk) => "walk",
                        Some(_) => "fly",
                    };
                    println!("navigation: {name}");
                }
                "r" => {
                    s.viewpoint = 0;
                    s.camera = camera_for(&self.scene, None);
                }
                "s" => {
                    let name = format!("screenshot-{}.png", chrono_free_stamp());
                    match screenshot(s, Path::new(&name)) {
                        Ok(()) => println!("saved {name}"),
                        Err(e) => eprintln!("screenshot failed: {e:#}"),
                    }
                }
                _ => return,
            },
            _ => return,
        }
        s.title_updated = Instant::now() - Duration::from_secs(1); // refresh the title now
        s.window.request_redraw();
    }
}

/// Seconds since 1970: unique enough for screenshot names, no extra crate.
fn chrono_free_stamp() -> u64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn load_shader(renderer: &mut Renderer, path: &Path) -> Result<(), ()> {
    let source = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("⚠ cannot read {}: {e}", path.display());
            return Err(());
        }
    };
    match renderer.reload_shader(&source) {
        Ok(()) => {
            println!("✔ shader {} loaded", path.display());
            Ok(())
        }
        Err(e) => {
            eprintln!("⚠ shader {} rejected; keeping the previous one.\n{e}", path.display());
            Err(())
        }
    }
}

/// Render the current view off-screen at window size and save it.
fn screenshot(s: &mut State, path: &Path) -> Result<()> {
    if let Some(t) = &s.truth {
        crate::headless::read_texture(&s.gpu, &t.tracer.output)?.save(path)?;
        return Ok(());
    }
    let size = (s.config.width, s.config.height);
    let target = Offscreen::new(&s.gpu.device, size, s.config.format);
    s.renderer.render(&target.view, size, &s.camera, &s.settings);
    target.read(&s.gpu)?.save(path)?;
    Ok(())
}

impl State {
    /// One truth-mode frame: more samples (unless the picture has converged), denoised, scaled to the window.
    fn draw_truth(&mut self, target: &wgpu::TextureView, window: (u32, u32)) {
        let Some(t) = &mut self.truth else { return };
        let gpu = &self.gpu;
        t.tracer.resize(&gpu.device, crate::pathtrace::live_size(&gpu.device, window));
        let size = t.tracer.size();
        let options = crate::pathtrace::TruthOptions {
            spp: 0,
            exposure: self.settings.exposure,
            headlight: self.settings.headlight.unwrap_or(t.scene_headlight),
            tone_map: self.settings.tone_map,
            denoise: self.denoise,
            bounces: 8,
        };
        let view_proj = self.camera.projection(size.0 as f32 / size.1.max(1) as f32) * self.camera.view();
        let taken = (view_proj, crate::pathtrace::TruthOptions { denoise: false, ..options });
        if t.taken != Some(taken) {
            t.tracer.reset();
            t.taken = Some(taken);
            t.per_frame = 1;
        }
        // Keep about 30 frames a second: more samples per frame while that holds, fewer when it doesn't.
        let dt = t.last.elapsed().as_secs_f32();
        t.last = Instant::now();
        if dt < 0.025 {
            t.per_frame = (t.per_frame + 1).min(crate::pathtrace::PARAM_SLOTS);
        } else if dt > 0.05 {
            t.per_frame = (t.per_frame / 2).max(1);
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let tracing = t.tracer.samples() < TRUTH_MAX_SPP;
        if tracing {
            for _ in 0..t.per_frame {
                t.tracer.record(&gpu.queue, &mut encoder, &self.camera, &options);
            }
        } else {
            // Converged: only redraw what is there (the exposure or the denoiser may have changed).
            t.tracer.record_display(&gpu.queue, &mut encoder, &options);
        }
        if self.denoise {
            t.tracer.denoise(&gpu.queue, &mut encoder, &options);
        }
        t.blit.draw(&gpu.device, &mut encoder, target, &t.tracer.output);
        gpu.queue.submit([encoder.finish()]);
        if tracing {
            self.window.request_redraw();
        }
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return; // minimised
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.gpu.device, &self.config);
        self.window.request_redraw();
    }

    fn draw(&mut self, scene_name: &str, stats_line: &str) {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                // The window changed under us: reconfigure and try next frame.
                self.surface.configure(&self.gpu.device, &self.config);
                self.window.request_redraw();
                return;
            }
            // Timeout / Occluded: skip this frame; the next redraw retries.
            other => {
                log::warn!("no frame this time: {other:?}");
                self.window.request_redraw();
                return;
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let size = (self.config.width, self.config.height);
        if self.truth.is_some() {
            self.draw_truth(&view, size);
            self.window.pre_present_notify();
            self.gpu.queue.present(frame);
            self.frames += 1;
            if self.title_updated.elapsed() > Duration::from_millis(500) {
                self.title_updated = Instant::now();
                let t = self.truth.as_ref().map_or(0, |t| t.tracer.samples());
                let d = if self.denoise { ", denoised" } else { "" };
                self.window.set_title(&format!("x3d-view — {scene_name} — truth mode, {t} spp{d} — {stats_line}"));
            }
            return;
        }
        let stats = self.renderer.render(&view, size, &self.camera, &self.settings);
        self.window.pre_present_notify();
        self.gpu.queue.present(frame);
        self.frames += 1;
        self.last_cpu_ms = stats.cpu_ms;

        if self.title_updated.elapsed() > Duration::from_millis(500) {
            self.title_updated = Instant::now();
            let s = &self.settings;
            let flags = [
                (s.wireframe, "wire"),
                (s.color_mode == ColorMode::Linear, "linear"),
                (!s.cull_back_faces, "no-cull"),
                (s.tone_map == ToneMap::Aces, "ACES"),
                (s.tone_map == ToneMap::Agx, "AgX"),
                (s.bloom > 0.0, "bloom"),
                (s.shadows, "shadows"),
                (self.shader_error, "⚠shader"),
            ];
            let flags: Vec<&str> = flags.iter().filter(|(on, _)| *on).map(|(_, n)| *n).collect();
            self.window.set_title(&format!(
                "x3d-view — {scene_name} — {} — {stats_line} — {} draws, {} lights, {:.2} ms CPU {}",
                s.view,
                stats.draw_calls,
                stats.lights,
                self.last_cpu_ms,
                flags.join(" ")
            ));
        }
    }
}

impl ApplicationHandler<UserEvent> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        match self.init(event_loop) {
            Ok(state) => {
                state.window.request_redraw();
                self.state = Some(state);
            }
            Err(e) => {
                self.failure = Some(e);
                event_loop.exit();
            }
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        let UserEvent::FileChanged(path) = event;
        if self.opts.shader.as_deref() == Some(path.as_path()) {
            if let Some(s) = &mut self.state {
                s.shader_error = load_shader(&mut s.renderer, &path).is_err();
                s.window.request_redraw();
            }
        } else {
            println!("↻ {} changed", path.display());
            self.reload_scene(&path);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(s) = &mut self.state {
                    s.resize(size);
                }
            }
            WindowEvent::DroppedFile(path) => self.reload_scene(&path),
            // A scene that listens to the keyboard gets the keys (all but Esc).
            WindowEvent::KeyboardInput { event, .. }
                if self.scene.has_key_sensors() && event.logical_key != Key::Named(NamedKey::Escape) =>
            {
                if let Some(k) = scene_key(&event.logical_key) {
                    if !event.repeat {
                        self.scene.key(k, event.state == ElementState::Pressed);
                    }
                    if let Some(s) = &self.state {
                        s.window.request_redraw();
                    }
                }
            }
            // Walking or flying: the arrows (and Page Up / Down) steer while held.
            WindowEvent::KeyboardInput { event, .. }
                if self.state.as_ref().is_some_and(|s| s.input.walker.is_some())
                    && steer_of(&event.logical_key).is_some() =>
            {
                if let (Some(s), Some((f, t, u))) = (&mut self.state, steer_of(&event.logical_key)) {
                    let k = if event.state == ElementState::Pressed { 1.0 } else { 0.0 };
                    if f != 0.0 {
                        s.input.steer.forward = f * k;
                    }
                    if t != 0.0 {
                        s.input.steer.turn = t * 1.5 * k;
                    }
                    if u != 0.0 {
                        s.input.steer.up = u * k;
                    }
                    s.window.request_redraw();
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed && !event.repeat => {
                self.key(&event.logical_key, event_loop);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if let Some(s) = &mut self.state {
                    use x3d_scene::pointer::PointerKind;
                    let down = state == ElementState::Pressed;
                    match button {
                        MouseButton::Left if down => {
                            s.input.sensing = point(s, &mut self.scene, PointerKind::Down);
                            s.input.orbiting = !s.input.sensing;
                            s.input.pressed_at = s.input.cursor;
                        }
                        MouseButton::Left => {
                            point(s, &mut self.scene, PointerKind::Up);
                            let click = !s.input.sensing
                                && matches!((s.input.pressed_at.take(), s.input.cursor),
                                    (Some((x0, y0)), Some((x, y))) if (x - x0).hypot(y - y0) < 4.0);
                            (s.input.orbiting, s.input.sensing) = (false, false);
                            if click {
                                if let Some(a) = anchor_under(s, &self.scene) {
                                    self.follow(&a);
                                }
                            }
                        }
                        MouseButton::Right | MouseButton::Middle => s.input.panning = down,
                        _ => {}
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(s) = &mut self.state {
                    let p = (position.x, position.y);
                    if let Some((x, y)) = s.input.cursor {
                        let (dx, dy) = ((p.0 - x) as f32, (p.1 - y) as f32);
                        if s.input.sensing {
                            // The sensor holding the pointer gets the motion (below).
                        } else if s.input.orbiting && s.input.walker.is_some() {
                            // Walking: drag to look around.
                            if let Some(w) = &mut s.input.walker {
                                w.look(dx * 0.004, -dy * 0.004);
                                s.camera = walk_camera(&s.camera, w);
                                s.input.walk_camera = Some(s.camera);
                            }
                            s.window.request_redraw();
                        } else if s.input.orbiting {
                            s.camera.orbit(dx, dy);
                            s.window.request_redraw();
                        } else if s.input.panning {
                            s.camera.pan(dx, dy, s.config.height as f32);
                            s.window.request_redraw();
                        }
                    }
                    s.input.cursor = Some(p);
                    if !s.input.orbiting && !s.input.panning {
                        point(s, &mut self.scene, x3d_scene::pointer::PointerKind::Move);
                        if !self.scene.anchors.is_empty() {
                            // Over an Anchor: say where a click leads, in the title bar.
                            let hover = anchor_under(s, &self.scene).map_or_else(String::new, |a| {
                                let to = match a.links.first() {
                                    Some(x3d_scene::Link::Viewpoint(v)) => format!("#{v}"),
                                    Some(x3d_scene::Link::File { path, .. }) => path.display().to_string(),
                                    Some(x3d_scene::Link::Web(u)) => u.clone(),
                                    None => String::new(),
                                };
                                if a.description.is_empty() { to } else { format!("{} ({to})", a.description) }
                            });
                            if hover != s.input.hover {
                                let title =
                                    if hover.is_empty() { "x3d-view".into() } else { format!("x3d-view — {hover}") };
                                s.window.set_title(&title);
                                s.input.hover = hover;
                            }
                        }
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if let Some(s) = &mut self.state {
                    let steps = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                    };
                    if let Some(w) = &mut s.input.walker {
                        // Walking: the wheel takes a step forward or back.
                        let ahead = Steer { forward: steps.signum(), ..Steer::default() };
                        w.step(&self.scene, ahead, 0.25 * steps.abs());
                        s.camera = walk_camera(&s.camera, w);
                        s.input.walk_camera = Some(s.camera);
                    } else {
                        s.camera.zoom(steps);
                    }
                    s.window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                // 🎨 Device lost (driver reset, GPU removed, TDR): everything
                // made from the old device is dead. Drop it all and build a
                // new window state on a fresh adapter + device.
                if self.state.as_ref().is_some_and(|s| s.gpu.is_lost()) {
                    log::error!("GPU device lost: rebuilding the renderer");
                    self.state = None;
                    let started = std::time::Instant::now();
                    match self.init(event_loop) {
                        Ok(state) => {
                            log::info!("recovered from device loss in {:.0} ms", started.elapsed().as_secs_f64() * 1e3);
                            state.window.request_redraw();
                            self.state = Some(state);
                        }
                        Err(e) => {
                            self.failure = Some(e.context("recovering from a lost GPU device"));
                            event_loop.exit();
                        }
                    }
                    return;
                }
                let name = self.opts.scene.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                let Some(s) = &mut self.state else { return };
                // Animation: run the event graph to "now", push what changed.
                let t = s.clock.now();
                let physics = self.physics.get_or_insert_with(|| x3d_physics::Physics::new(&self.scene));
                let animated = !self.scene.animation.is_empty()
                    || !physics.is_empty()
                    || self.scene.has_geo_lods()
                    || self.scene.has_dis();
                // Walking or flying: move by the keys held since the last frame.
                let mut walking = false;
                if let Some(w) = &mut s.input.walker {
                    if s.input.walk_camera != Some(s.camera) {
                        *w = Walker::new(s.camera.eye(), s.camera.forward(), w.mode);
                    }
                    let now = Instant::now();
                    let dt = s.input.stepped_at.map_or(0.0, |t| (now - t).as_secs_f32()).min(0.1);
                    let stepped = w.step(&self.scene, s.input.steer, dt);
                    s.camera = walk_camera(&s.camera, w);
                    s.input.walk_camera = Some(s.camera);
                    let falling = w.mode == Mode::Walk && !stepped.grounded && w.fall > 0.0;
                    walking = s.input.steer != Steer::default() || falling;
                    s.input.stepped_at = walking.then_some(now);
                }
                if !animated && self.scene.follows_viewer() {
                    // Nothing runs, but Billboards follow the camera.
                    let aspect = s.config.width as f32 / s.config.height.max(1) as f32;
                    if self.scene.set_view(s.camera.viewer(aspect), s.config.width, s.config.height) {
                        let changes = x3d_scene::runtime::Changes { transforms: true, ..Default::default() };
                        s.renderer.update(&self.scene, &changes);
                    }
                }
                if animated {
                    s.renderer.advance_particles(&self.scene, t);
                    let aspect = s.config.width as f32 / s.config.height.max(1) as f32;
                    let turned = self.scene.set_view(s.camera.viewer(aspect), s.config.width, s.config.height);
                    let dir = self.opts.scene.parent();
                    let scripts = self.scripts.get_or_insert_with(|| crate::scripts::Scripts::new(&self.scene, dir));
                    if self.dis.is_none() && self.scene.has_dis() {
                        let wall = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(0.0, |d| d.as_secs_f64());
                        self.scene.dis_set_clock(wall, t);
                        match crate::disnet::DisNet::open(&self.scene) {
                            Ok(net) => {
                                for n in &net.notes {
                                    log::warn!("{n}");
                                }
                                self.dis = Some(net);
                            }
                            Err(e) => log::warn!("DIS: no network: {e}"),
                        }
                    }
                    if let Some(net) = &mut self.dis {
                        net.receive(&mut self.scene);
                    }
                    let mut changes = scripts.advance(&mut self.scene, t);
                    if let Some(net) = &mut self.dis {
                        net.send(&mut self.scene);
                    }
                    changes.transforms |= turned;
                    if physics.step_to(&mut self.scene, t) {
                        changes.transforms = true;
                        changes.lights = true;
                    }
                    // A ROUTEd set_bind moved the Viewpoint stack: the camera goes there, by the
                    // NavigationInfo's transition.
                    if let Some(vp) = changes.viewpoint.filter(|&vp| vp < self.scene.viewpoints.len()) {
                        s.viewpoint = vp;
                    }
                    if crate::headless::follow_viewpoint(&self.scene, changes.viewpoint, &mut s.camera, &mut s.glide) {
                        s.window.request_redraw();
                    }
                    s.renderer.update(&self.scene, &changes);
                }
                let st = self.scene.report.stats;
                let mut stats_line = format!("{} tris, {} lines", st.triangles, st.line_segments);
                if animated {
                    stats_line +=
                        &format!(", t {t:.1} s{}", if matches!(s.clock, Clock::Paused { .. }) { " ⏸" } else { "" });
                }
                s.draw(&name, &stats_line);
                // Keep frames coming while something moves (Wait would stall otherwise).
                if walking || animated && matches!(s.clock, Clock::Running { .. }) {
                    s.window.request_redraw();
                }

                // Scripted runs (CI, Xvfb): screenshot after N frames, then quit.
                if let Some(n) = self.opts.exit_after {
                    if s.frames >= n {
                        if let Some(path) = &self.opts.screenshot {
                            match screenshot(s, path) {
                                Ok(()) => println!("saved {}", path.display()),
                                Err(e) => self.failure = Some(e),
                            }
                        }
                        event_loop.exit();
                    } else {
                        s.window.request_redraw();
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod help_tests {
    /// Every letter key the window handles is in [`super::HELP`] (the README's key table is checked
    /// against HELP by `tests/readme_keys.rs`).
    #[test]
    fn every_handled_key_is_in_the_help() {
        let src = include_str!("viewer.rs");
        let handled: Vec<char> = src
            .lines()
            .filter_map(|l| {
                let l = l.trim_start();
                let b = l.as_bytes();
                (b.len() > 6 && b[0] == b'"' && b[2] == b'"' && l[3..].starts_with(" =>") && b[1].is_ascii_lowercase())
                    .then(|| char::from(b[1]))
            })
            .collect();
        assert!(handled.len() > 15, "found the key arms: {handled:?}");
        // A key in HELP is a lone capital letter ("W      wireframe", "F  frame everything").
        let help_keys: Vec<char> = super::HELP
            .split_whitespace()
            .filter_map(|w| match w.as_bytes() {
                [k] if k.is_ascii_uppercase() => Some(char::from(k.to_ascii_lowercase())),
                _ => None,
            })
            .collect();
        let missing: Vec<char> = handled.iter().copied().filter(|k| !help_keys.contains(k)).collect();
        assert!(missing.is_empty(), "keys handled but not in HELP: {missing:?}");
    }
}
