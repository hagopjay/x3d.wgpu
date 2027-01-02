//! `x3d-view`: look at X3D files on the GPU.
//!
//! ```text
//! x3d-view view   scenes/still_life.x3d            # interactive window
//! x3d-view render scenes/still_life.x3d -o out.png # headless PNG
//! x3d-view render scenes/still_life.x3d --sheet -o sheet.png   # all 6 debug views
//! x3d-view info   scenes/still_life.x3d            # what was kept / skipped
//! x3d-view adapters                                # which GPUs wgpu can see
//! x3d-view behaviour door.x3d --targets Door --dur-ms 4600 --click Button@588   # JSON samples, no GPU
//! ```
//!
//! 🦀 `clap`'s derive API: the CLI *is* these structs. Doc comments become
//! `--help` text, field types become parsers, enums become subcommands.

use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use x3d_render::cull::Cull;
use x3d_render::renderer::{Encode, IblModel};
use x3d_render::{Backend, ColorMode, DebugView, Gpu, Profile, RenderSettings, Shot, ToneMap};
use x3d_scene::LoadOptions;

#[derive(Parser, Debug)]
#[command(name = "x3d-view", version, about = "A wgpu (Vulkan) renderer for X3D scenes")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Open an interactive window.
    #[cfg(feature = "window")]
    View {
        file: PathBuf,
        /// Load the WGSL shader from this file and hot-reload it on save.
        #[arg(long)]
        shader: Option<PathBuf>,
        /// Save a PNG here after --exit-after frames, then quit (for scripts/CI).
        #[arg(long, requires = "exit_after")]
        screenshot: Option<PathBuf>,
        #[arg(long)]
        exit_after: Option<u32>,
        /// Start in truth mode (the live path tracer; X toggles it).
        #[arg(long)]
        truth: bool,
        #[command(flatten)]
        common: Common,
    },
    /// Render to a PNG without a window.
    Render {
        file: PathBuf,
        #[arg(short, long, default_value = "out.png")]
        output: PathBuf,
        /// Which <Viewpoint> (0-based). Default: the first, or frame the scene.
        #[arg(long)]
        viewpoint: Option<usize>,
        /// A contact sheet of every debug view instead of one image.
        #[arg(long)]
        sheet: bool,
        /// Seconds after loading: TimeSensors and ROUTEs run up to this moment.
        #[arg(long, default_value_t = 0.0)]
        time: f64,
        /// Truth mode: path trace this many samples per pixel instead of rasterizing (needs compute).
        #[arg(long, default_value_t = 0)]
        truth: u32,
        /// Truth mode: run the à-trous denoiser over the result (for previews at a few samples per pixel).
        #[arg(long)]
        denoise: bool,
        /// Truth mode: the longest path, in bounces.
        #[arg(long, default_value_t = 8)]
        bounces: u32,
        /// Feed the scripted DIS exercise (what `dis-send` sends) into the scene's DIS nodes up to `--time`,
        /// on a virtual clock: a reproducible still of a DIS scene without a network.
        #[arg(long)]
        exercise: bool,
        #[command(flatten)]
        common: Common,
    },
    /// S7 perception: what is visible from a viewpoint, by name (nearest DEF, PROTO instance, traits),
    /// with pixel counts, share of the view and bounding box. `--json` for agents (x3d_mcp `perceive`).
    Perceive {
        file: PathBuf,
        /// Which <Viewpoint> (0-based). Default: the first, or frame the scene.
        #[arg(long)]
        viewpoint: Option<usize>,
        /// Eye position "x,y,z" (with --target, instead of a Viewpoint).
        #[arg(long)]
        eye: Option<String>,
        /// Point looked at, "x,y,z".
        #[arg(long)]
        target: Option<String>,
        /// Vertical field of view in radians (with --eye).
        #[arg(long, default_value_t = 0.785)]
        fov: f32,
        /// Seconds after loading: TimeSensors and ROUTEs run up to this moment.
        #[arg(long, default_value_t = 0.0)]
        time: f64,
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        common: Common,
    },
    /// Vision-dataset AOVs from one camera: rgb.png, instance.png, depth.pfm (planar metres),
    /// normal.pfm (world space), camera.json (K, OpenCV and OpenGL extrinsics), labels.json, manifest.json.
    Aov {
        file: PathBuf,
        /// Folder to write the AOVs to.
        #[arg(long, short)]
        out: PathBuf,
        /// Which <Viewpoint> (0-based). Default: the first, or frame the scene.
        #[arg(long)]
        viewpoint: Option<usize>,
        /// Seconds after loading: TimeSensors and ROUTEs run up to this moment.
        #[arg(long, default_value_t = 0.0)]
        time: f64,
        #[command(flatten)]
        common: Common,
    },
    /// Render N frames off-screen and print per-pass GPU times (timestamp
    /// queries), CPU time, culling counts and pipeline-cache effect.
    Bench {
        file: PathBuf,
        #[arg(long, default_value_t = 60)]
        frames: usize,
        #[arg(long)]
        viewpoint: Option<usize>,
        #[arg(long, default_value_t = 0.0)]
        time: f64,
        /// Refill every PointSet with this many points of a made-up scan (times the GPU point-cloud path).
        #[arg(long)]
        points: Option<usize>,
        #[command(flatten)]
        common: Common,
    },
    /// A/B test renderer features: for each scene and feature, time the same orbit with the feature
    /// off (A) and on (B) in alternating rounds, diff a still of each, and write a self-contained
    /// HTML report (plus JSON samples and a Chrome trace if asked). `--list` names the features.
    Abtest {
        /// Scenes to test (one or more).
        #[arg(required_unless_present = "list")]
        files: Vec<PathBuf>,
        /// Features to switch, comma-separated (default: all of `--list`).
        #[arg(long, value_delimiter = ',')]
        feature: Vec<String>,
        /// Your own A side, e.g. "cull=off,msaa=1" (needs --b; replaces --feature).
        #[arg(long, requires = "b")]
        a: Option<String>,
        /// Your own B side, e.g. "cull=gpu".
        #[arg(long, requires = "a")]
        b: Option<String>,
        /// Frames per side, split over the rounds.
        #[arg(long, default_value_t = 120)]
        frames: usize,
        /// Alternating rounds (A B, B A, …); each builds a fresh renderer.
        #[arg(long, default_value_t = 4)]
        rounds: usize,
        #[arg(long, default_value = "abtest.html")]
        report: PathBuf,
        /// Also write every sample as JSON.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Also write a Chrome trace (Perfetto, chrome://tracing).
        #[arg(long)]
        trace: Option<PathBuf>,
        /// Time only; skip the stills and their diff.
        #[arg(long)]
        no_images: bool,
        /// List the built-in features and exit.
        #[arg(long)]
        list: bool,
        #[arg(long)]
        viewpoint: Option<usize>,
        #[arg(long, default_value_t = 0.0)]
        time: f64,
        #[command(flatten)]
        common: Common,
    },
    /// Render conformance/expected.json and write a receipt (every number
    /// names its source: the measurement, the validator, the adapter).
    Conform {
        /// The conformance folder (expected.json, validators/, scenes/).
        #[arg(default_value = "conformance")]
        dir: PathBuf,
        /// Write the JSON receipt here.
        #[arg(long)]
        receipt: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = Backend::Auto)]
        backend: Backend,
    },
    /// Per-node coverage for the multi-renderer audit: what the loader says
    /// about each node name, and (with --scenes) what loading and rendering
    /// `<scenes>/<Node>.x3d` really did, with the Vulkan validation result.
    Coverage {
        /// A JSON object whose keys are node names (values may carry `comp`).
        nodes: PathBuf,
        /// A folder of one minimal scene per node, named `<Node>.x3d`.
        #[arg(long)]
        scenes: Option<PathBuf>,
        /// Write each node's PNG here (needs --scenes).
        #[arg(long)]
        png_dir: Option<PathBuf>,
        /// Write the JSON table here (default: stdout).
        #[arg(long)]
        json: Option<PathBuf>,
        #[command(flatten)]
        common: Common,
    },
    /// Print what the loader kept, approximated and skipped.
    Info {
        file: PathBuf,
        /// List every shape, too.
        #[arg(long)]
        shapes: bool,
        /// Also load Inlines marked load='false'.
        #[arg(long)]
        load_all_inlines: bool,
    },
    /// Translate and compile every ComposedShader in a file; show what fails and why.
    Shaders {
        file: PathBuf,
        /// Print the translated GLSL 4.50 too.
        #[arg(long)]
        show: bool,
    },
    /// Run the animation on a virtual clock and print every sample as JSON
    /// (the rows the cross-engine behaviour judge grades). Needs no GPU.
    Behaviour {
        file: PathBuf,
        /// Transforms to sample, by DEF (comma-separated).
        #[arg(long, value_delimiter = ',')]
        targets: Vec<String>,
        /// Pointer channels: a JSON array (or @file) of objects with `id`,
        /// `kind` ("mat" or "vis"), `def`, `field` ("baseColorFactor",
        /// "emissiveFactor", "whichChoice", "visible"), and for a Switch `eq`
        /// and `childVisible`, for a material `matType`.
        #[arg(long)]
        ptr: Option<String>,
        /// How long to run, in ms after loading.
        #[arg(long, default_value_t = 5000.0)]
        dur_ms: f64,
        /// Sample spacing in ms (60 Hz by default).
        #[arg(long, default_value_t = 1000.0 / 60.0)]
        dt_ms: f64,
        /// A click on the geometry of the node DEFed DEF at MS after loading:
        /// `DEF@MS`. Repeatable; reaches the TouchSensors beside it.
        #[arg(long, value_name = "DEF@MS")]
        click: Vec<String>,
        /// Write the JSON here (default: stdout).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Also load Inlines marked load='false'.
        #[arg(long)]
        load_all_inlines: bool,
    },
    /// List the GPU adapters wgpu can see.
    Adapters {
        #[arg(long, value_enum, default_value_t = Backend::Auto)]
        backend: Backend,
        /// Also open the best adapter and print the budget table: every
        /// setting this GPU gets and the limit/feature it came from.
        #[arg(long)]
        budget: bool,
        #[arg(long, value_enum, default_value_t = Profile::Auto)]
        profile: Profile,
    },
    /// Send the scripted DIS exercise (31 invented tracks over all nine dead-reckoning algorithms) over UDP,
    /// for `view` on a scene with a DISEntityManager, or any other DIS application.
    DisSend {
        /// Multicast group, broadcast address (ending .255) or host.
        #[arg(long, default_value = "239.1.2.3")]
        address: String,
        #[arg(long, default_value_t = 3000)]
        port: u16,
        /// Stop after this many seconds (default: run until stopped).
        #[arg(long)]
        seconds: Option<f64>,
        /// Send every track at this rate (Hz) instead of by the 1 m / 3° thresholds.
        #[arg(long)]
        rate: Option<f64>,
        /// How many of the 31 tracks.
        #[arg(long, default_value_t = 31)]
        tracks: usize,
        /// Add a raid on the centre: hostiles, interceptors and explosions, a new one every 28 s.
        #[arg(long)]
        raid: bool,
        /// With `--raid`: hold fire, then launch at every raider at once.
        #[arg(long, requires = "raid")]
        volley: bool,
    },
}

/// Options shared by `view` and `render`.
/// 🦀 `#[command(flatten)]` splices these fields into each subcommand.
#[derive(Args, Debug)]
struct Common {
    #[arg(long, value_enum, default_value_t = Backend::Auto)]
    backend: Backend,
    /// `weak` emulates a WebGL2-class GPU (downlevel limits, no optional features).
    #[arg(long, value_enum, default_value_t = Profile::Auto)]
    profile: Profile,
    /// Image or window size, e.g. 1920x1080.
    #[arg(long, default_value = "1280x720")]
    size: Size,
    /// Multisample anti-aliasing: 1 (off) or 4.
    #[arg(long, default_value_t = 4)]
    msaa: u32,
    #[arg(long, value_enum, default_value_t = DebugView::Lit)]
    view: DebugView,
    #[arg(long, value_enum, default_value_t = ColorMode::Display)]
    color_mode: ColorMode,
    #[arg(long)]
    wireframe: bool,
    /// Force the headlight on or off (default: what the scene's NavigationInfo says).
    #[arg(long)]
    headlight: Option<bool>,
    /// Don't cull back faces, even of solid geometry.
    #[arg(long)]
    no_cull: bool,
    /// Segments around spheres, cylinders and cones.
    #[arg(long, default_value_t = 48)]
    segments: u32,
    /// Fail on the first bad node instead of skipping it.
    #[arg(long)]
    strict: bool,
    /// Draw GaussianSplats unsorted (a control for the splat witness: the picture must change).
    #[arg(long)]
    unsorted_splats: bool,
    /// Also load Inlines marked load='false'.
    #[arg(long)]
    load_all_inlines: bool,
    /// Brighten or darken PhysicalMaterial lighting (1 = as X_ITE draws it);
    /// with --tone-map or --bloom, all light.
    #[arg(long, default_value_t = 1.0)]
    exposure: f32,
    /// Multiply line widths and point sizes (e.g. 2 on a HiDPI screen).
    #[arg(long, default_value_t = 1.0)]
    line_scale: f32,
    /// Don't draw line geometry (IndexedLineSet, LineSet).
    #[arg(long)]
    hide_lines: bool,
    /// Don't draw PointSets.
    #[arg(long)]
    hide_points: bool,
    /// Tone-mapping curve; anything but `off` renders in HDR first.
    #[arg(long, value_enum, default_value_t = ToneMap::Off)]
    tone_map: ToneMap,
    /// Bloom strength (0 = off; 0.05–0.3 is a good range).
    #[arg(long, default_value_t = 0.0)]
    bloom: f32,
    /// Linear brightness where bloom starts.
    #[arg(long, default_value_t = 0.8)]
    bloom_threshold: f32,
    /// Shadows: lights with X3D shadows='true' (or the first DirectionalLight).
    #[arg(long)]
    shadows: bool,
    /// Frustum culling: off, cpu, or gpu (compute pass + indirect draws).
    #[arg(long, value_enum, default_value_t = Cull::Cpu)]
    cull: Cull,
    /// EnvironmentLight shading: single, split or multi (multiple scattering).
    #[arg(long, value_enum, default_value_t = IblModel::Multi)]
    ibl: IblModel,
    /// Linear → display: srgb (the standard) or gamma22 (what X_ITE writes).
    #[arg(long, value_enum, default_value_t = Encode::Srgb)]
    encode: Encode,
    /// Temporal anti-aliasing (renders in HDR; a still accumulates 16 jittered frames).
    #[arg(long)]
    taa: bool,
    /// Ground-truth ambient occlusion strength, 0–1 (0 = off; renders in HDR).
    #[arg(long, default_value_t = 0.0)]
    ao: f32,
    /// AO radius in scene units (0 = 4 % of the scene's size).
    #[arg(long, default_value_t = 0.0)]
    ao_radius: f32,
    /// Order-independent transparency (weighted-blended) instead of sorting transparent shapes.
    #[arg(long)]
    oit: bool,
    /// Draw every point of large PointSets (no thinning out where points crowd under a pixel).
    #[arg(long)]
    no_point_lod: bool,
}

impl Common {
    fn settings(&self) -> RenderSettings {
        RenderSettings {
            view: self.view,
            color_mode: self.color_mode,
            wireframe: self.wireframe,
            headlight: self.headlight,
            cull_back_faces: !self.no_cull,
            exposure: self.exposure,
            line_scale: self.line_scale,
            show_lines: !self.hide_lines,
            show_points: !self.hide_points,
            tone_map: self.tone_map,
            bloom: self.bloom,
            bloom_threshold: self.bloom_threshold,
            shadows: self.shadows,
            cull: self.cull,
            ibl: self.ibl,
            encode: self.encode,
            unsorted_splats: self.unsorted_splats,
            taa: self.taa,
            ao: self.ao,
            ao_radius: self.ao_radius,
            oit: self.oit,
            point_lod: !self.no_point_lod,
        }
    }
    fn load_options(&self) -> LoadOptions {
        LoadOptions { segments: self.segments, strict: self.strict, load_all_inlines: self.load_all_inlines }
    }
}

/// `1280x720` → `Size(1280, 720)`.
/// 🦀 A *newtype* with `FromStr` is all clap needs to parse a custom type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Size(u32, u32);

impl FromStr for Size {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (w, h) = s.split_once(['x', 'X', '×']).ok_or("expected WIDTHxHEIGHT, e.g. 1280x720")?;
        let parse = |v: &str| v.trim().parse::<u32>().map_err(|e| format!("`{v}`: {e}"));
        match (parse(w)?, parse(h)?) {
            (0, _) | (_, 0) => Err("width and height must be > 0".into()),
            (w, h) => Ok(Self(w, h)),
        }
    }
}

fn main() -> Result<()> {
    // RUST_LOG=info (or debug, or wgpu_core=warn,x3d_render=debug) for more detail.
    x3d_render::validation::install("warn");
    let cli = Cli::parse();
    match cli.command {
        #[cfg(feature = "window")]
        Command::View { file, shader, screenshot, exit_after, truth, common } => {
            x3d_render::viewer::run(x3d_render::viewer::ViewerOptions {
                scene: file,
                shader,
                backend: common.backend,
                profile: common.profile,
                msaa: common.msaa,
                size: (common.size.0, common.size.1),
                settings: common.settings(),
                load: common.load_options(),
                screenshot,
                exit_after,
                truth,
            })
        }
        Command::Conform { dir, receipt, backend } => {
            let gpu = Gpu::headless(backend)?;
            let root = dir.parent().map(Path::to_path_buf).unwrap_or_default();
            let r = x3d_render::conform::run(&gpu, &root, &dir)?;
            println!("adapter: {}\nvalidator: {}\n", gpu.describe(), r.json["validator"]);
            print!("{}", r.table());
            println!("\n{}", r.json["summary"]);
            let v = &r.json["api_validation"];
            println!(
                "Vulkan validation: layer {} version {} enabled {} errors {} warnings {}",
                v["layer"], v["layer_version"], v["enabled"], v["errors"], v["warnings"]
            );
            if let Some(path) = receipt {
                std::fs::write(&path, serde_json::to_string_pretty(&r.json)?)?;
                println!("receipt: {}", path.display());
            }
            if let Some(why) = &r.validation_failure {
                bail!("conformance failed: {why}");
            }
            if !r.passed() {
                bail!("conformance failed");
            }
            Ok(())
        }
        Command::Abtest {
            files,
            feature,
            a,
            b,
            frames,
            rounds,
            report,
            json,
            trace,
            no_images,
            list,
            viewpoint,
            time,
            common,
        } => {
            use x3d_render::abtest;
            if list {
                for (name, about, a, b) in abtest::PRESETS {
                    println!("{name:<9} {about}\n          A: {a}   B: {b}");
                }
                return Ok(());
            }
            let base = Shot {
                size: (common.size.0, common.size.1),
                msaa: common.msaa,
                settings: common.settings(),
                viewpoint,
            };
            let features: Vec<abtest::Feature> = match (&a, &b) {
                (Some(a), Some(b)) => vec![abtest::custom(&base, a, b).map_err(anyhow::Error::msg)?],
                _ if feature.is_empty() => abtest::PRESETS
                    .iter()
                    .map(|p| abtest::preset(p.0, &base))
                    .collect::<Result<_, _>>()
                    .map_err(anyhow::Error::msg)?,
                _ => feature
                    .iter()
                    .map(|f| abtest::preset(f, &base))
                    .collect::<Result<_, _>>()
                    .map_err(anyhow::Error::msg)?,
            };
            let gpu = Gpu::headless_with(common.backend, common.profile)?;
            let mut out = abtest::AbReport::new(&gpu, base.size, frames, rounds);
            for file in &files {
                let mut scene = x3d_scene::load_with(file, &common.load_options())
                    .with_context(|| format!("loading {}", file.display()))?;
                scene.advance(0.0);
                if let Some(i) = viewpoint {
                    check_viewpoint(&scene, i)?;
                    scene.bind_viewpoint(i);
                    scene.advance(0.0);
                }
                scene.advance_to(time);
                let name =
                    file.file_stem().map_or_else(|| file.display().to_string(), |s| s.to_string_lossy().into_owned());
                for f in &features {
                    eprintln!("{name}: {} ({} against {})", f.name, f.a.label, f.b.label);
                    out.cases.push(abtest::run_case(&gpu, &scene, &name, f, frames, rounds, !no_images)?);
                }
            }
            print!("{out}");
            std::fs::write(&report, abtest::html(&out)).with_context(|| format!("writing {}", report.display()))?;
            println!("report: {}", report.display());
            if let Some(path) = json {
                std::fs::write(&path, serde_json::to_string_pretty(&abtest::json(&out))?)?;
                println!("samples: {}", path.display());
            }
            if let Some(path) = trace {
                std::fs::write(&path, serde_json::to_string(&abtest::trace(&out))?)?;
                println!("trace: {} (open in https://ui.perfetto.dev)", path.display());
            }
            Ok(())
        }
        Command::Bench { file, frames, viewpoint, time, points, common } => {
            let mut scene = x3d_scene::load_with(&file, &common.load_options())
                .with_context(|| format!("loading {}", file.display()))?;
            if let Some(n) = points {
                let clouds = x3d_render::bench::densify_points(&mut scene, n);
                println!("{clouds} PointSet(s) refilled with {n} points each");
            }
            scene.advance(0.0);
            if let Some(i) = viewpoint {
                check_viewpoint(&scene, i)?;
                scene.bind_viewpoint(i);
                scene.advance(0.0);
            }
            scene.advance_to(time);
            let gpu = Gpu::headless_with(common.backend, common.profile)?;
            let shot = Shot {
                size: (common.size.0, common.size.1),
                msaa: common.msaa,
                settings: common.settings(),
                viewpoint,
            };
            println!(
                "{} at {}×{}, msaa {}, {:?}",
                file.display(),
                shot.size.0,
                shot.size.1,
                shot.msaa,
                shot.settings.cull
            );
            print!("{}", x3d_render::bench::bench(&gpu, &scene, &shot, frames));
            Ok(())
        }
        Command::Aov { file, out, viewpoint, time, common } => {
            let mut scene = x3d_scene::load_with(&file, &common.load_options())
                .with_context(|| format!("loading {}", file.display()))?;
            scene.advance(0.0);
            if let Some(i) = viewpoint {
                check_viewpoint(&scene, i)?;
                scene.bind_viewpoint(i);
                scene.advance(0.0);
            }
            scene.advance_to(time);
            let gpu = Gpu::headless_with(common.backend, common.profile)?;
            let mut r = x3d_render::Renderer::new(&gpu, wgpu::TextureFormat::Rgba8Unorm, 1);
            r.set_scene(&scene);
            let cam = x3d_render::headless::camera_for(&scene, viewpoint);
            let aovs = x3d_render::aov::render(&gpu, &mut r, &scene, &cam, (common.size.0, common.size.1))?;
            let manifest = x3d_render::aov::write(&out, &aovs, &scene, &file.display().to_string())?;
            println!("{}", serde_json::to_string_pretty(&manifest)?);
            Ok(())
        }
        Command::Perceive { file, viewpoint, eye, target, fov, time, json, common } => {
            let mut scene = x3d_scene::load_with(&file, &common.load_options())
                .with_context(|| format!("loading {}", file.display()))?;
            scene.advance(0.0);
            if let Some(i) = viewpoint {
                check_viewpoint(&scene, i)?;
                scene.bind_viewpoint(i);
                scene.advance(0.0);
            }
            scene.advance_to(time);
            let gpu = Gpu::headless_with(common.backend, common.profile)?;
            let mut r = x3d_render::Renderer::new(&gpu, wgpu::TextureFormat::Rgba8Unorm, 1);
            r.set_scene(&scene);
            let mut cam = x3d_render::headless::camera_for(&scene, viewpoint);
            let v3 = |s: &str| -> Result<glam::Vec3> {
                let n: Vec<f32> =
                    s.split([',', ' ']).filter(|w| !w.is_empty()).map(str::parse).collect::<Result<_, _>>()?;
                anyhow::ensure!(n.len() == 3, "expected x,y,z, got {s:?}");
                Ok(glam::Vec3::new(n[0], n[1], n[2]))
            };
            if let Some(e) = &eye {
                let e = v3(e)?;
                let t = target.as_deref().map(v3).transpose()?.unwrap_or(cam.target);
                let back = (e - t).normalize_or(glam::Vec3::Z);
                cam.target = t;
                cam.distance = (e - t).length().max(1e-3);
                cam.yaw = back.x.atan2(back.z);
                cam.pitch = back.y.clamp(-1.0, 1.0).asin();
                cam.field_of_view = fov;
                cam.scene_radius = cam.scene_radius.max(cam.distance);
            }
            let size = (common.size.0, common.size.1);
            let seen = x3d_render::perception::perceive(&gpu, &mut r, &scene, &cam, size);
            if json {
                let items: Vec<serde_json::Value> = seen
                    .iter()
                    .map(|s| {
                        serde_json::json!({
                            "def": s.def, "kind": s.kind, "label": s.label,
                            "instance": s.instance.as_ref().map(|(i, p, t)| serde_json::json!({"name": i, "proto": p, "traits": t})),
                            "pixels": s.pixels, "share": s.share, "bbox": s.bbox, "centroid": s.centroid,
                        })
                    })
                    .collect();
                let eye = cam.eye();
                println!(
                    "{}",
                    serde_json::json!({
                        "file": file.display().to_string(), "size": [size.0, size.1],
                        "camera": {"eye": eye.to_array(), "target": cam.target.to_array(), "fov": cam.field_of_view},
                        "visible": items,
                        "engine": "x3d.wgpu S7 perceive (ObjectId view)"
                    })
                );
            } else {
                print!("{}", x3d_render::perception::describe(&seen));
            }
            Ok(())
        }
        Command::Render { file, output, viewpoint, sheet, time, truth, denoise, bounces, exercise, common } => {
            let t0 = Instant::now();
            let mut scene = x3d_scene::load_with(&file, &common.load_options())
                .with_context(|| format!("loading {}", file.display()))?;
            // Like a browser's first frame: animations show their state at `time`. The camera stands where the
            // shot is taken from the start, so ProximitySensors and VisibilitySensors see it.
            if let Some(i) = viewpoint {
                check_viewpoint(&scene, i)?;
            }
            let aspect = common.size.0 as f32 / common.size.1.max(1) as f32;
            scene.set_view(
                x3d_render::headless::camera_for(&scene, viewpoint).viewer(aspect),
                common.size.0,
                common.size.1,
            );
            let mut scripts = x3d_render::scripts::Scripts::new(&scene, file.parent());
            scripts.advance(&mut scene, 0.0); // load: the first Viewpoint is bound, intros start
            if let Some(i) = viewpoint {
                scene.bind_viewpoint(i);
                scripts.advance(&mut scene, 0.0);
            }
            if exercise {
                let mut sender = x3d_scene::dis::exercise::Sender::new(x3d_scene::dis::exercise::Exercise::standard());
                x3d_scene::dis::exercise::play(&mut scene, &mut sender, time, 0.05, |s, t| {
                    scripts.advance_to(s, t);
                });
            } else {
                scripts.advance_to(&mut scene, time);
            }
            for line in scripts.log() {
                eprintln!("{line}");
            }
            // Rigid bodies: simulate from load to `time` in fixed steps (reproducible).
            x3d_physics::Physics::new(&scene).step_to(&mut scene, time);
            let t_load = t0.elapsed();
            if !scene.report.is_lossless() {
                eprint!("{}", scene.report);
            }
            if let Some(i) = viewpoint {
                check_viewpoint(&scene, i)?;
            }
            let gpu = Gpu::headless_with(common.backend, common.profile)?;
            let shot = Shot {
                size: (common.size.0, common.size.1),
                msaa: common.msaa,
                settings: common.settings(),
                viewpoint,
            };
            let t1 = Instant::now();
            let image = if truth > 0 {
                if !gpu.budget.gpu_cull {
                    bail!("truth mode needs compute shaders, which {} does not offer", gpu.describe());
                }
                let camera = x3d_render::headless::camera_for(&scene, viewpoint);
                let options = x3d_render::pathtrace::TruthOptions {
                    spp: truth,
                    exposure: shot.settings.exposure,
                    headlight: shot.settings.headlight.unwrap_or(scene.headlight),
                    tone_map: shot.settings.tone_map,
                    denoise,
                    bounces,
                };
                x3d_render::pathtrace::render(&gpu, &scene, &camera, shot.size, &options)?
            } else if sheet {
                x3d_render::render_sheet(&gpu, &scene, &shot)?
            } else {
                x3d_render::render_scene(&gpu, &scene, &shot)?
            };
            let t_render = t1.elapsed();
            image.save(&output).with_context(|| format!("writing {}", output.display()))?;
            println!(
                "{} → {} ({}×{}) on {} — load {:.1} ms, render+readback {:.1} ms",
                file.display(),
                output.display(),
                image.width(),
                image.height(),
                gpu.describe(),
                t_load.as_secs_f64() * 1e3,
                t_render.as_secs_f64() * 1e3
            );
            Ok(())
        }
        Command::Coverage { nodes, scenes, png_dir, json, common } => {
            let list: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&nodes)?)?;
            let map = list.as_object().context("nodes file must be a JSON object keyed by node name")?;
            let gpu = if scenes.is_some() { Some(Gpu::headless_with(common.backend, common.profile)?) } else { None };
            if let Some(d) = &png_dir {
                std::fs::create_dir_all(d)?;
            }
            let mut rows = Vec::new();
            for (name, meta) in map {
                let mut row = serde_json::json!({
                    "node": name,
                    "comp": meta.get("comp"),
                    "static": x3d_scene::support::static_support(name).as_str(),
                });
                if let (Some(dir), Some(gpu)) = (&scenes, &gpu) {
                    let file = dir.join(format!("{name}.x3d"));
                    if !file.exists() {
                        row["observed"] = "no_scene".into();
                    } else {
                        let mark = x3d_render::validation::mark();
                        match x3d_scene::load_with(&file, &common.load_options()) {
                            Err(e) => {
                                row["observed"] = "load_error".into();
                                row["error"] = e.to_string().into();
                            }
                            Ok(mut scene) => {
                                scene.advance(0.0);
                                let r = &scene.report;
                                let seen = |m: &std::collections::BTreeMap<String, usize>| {
                                    m.keys().any(|k| k == name || k.starts_with(&format!("{name} ")))
                                };
                                row["observed"] = if seen(&r.unsupported) {
                                    "skipped"
                                } else if seen(&r.approximated) {
                                    "approximated"
                                } else if seen(&r.ignored) {
                                    "ignored"
                                } else {
                                    "loaded"
                                }
                                .into();
                                row["report"] = serde_json::json!({
                                    "unsupported": r.unsupported, "approximated": r.approximated, "ignored": r.ignored,
                                    "warnings": r.warnings, "triangles": r.stats.triangles });
                                let shot = Shot {
                                    size: (common.size.0, common.size.1),
                                    msaa: common.msaa,
                                    settings: common.settings(),
                                    viewpoint: None,
                                };
                                match x3d_render::render_scene(gpu, &scene, &shot) {
                                    Ok(img) => {
                                        let lit =
                                            img.pixels().filter(|p| p.0[..3] != img.get_pixel(0, 0).0[..3]).count();
                                        row["pixels_differing_from_corner"] = lit.into();
                                        if let Some(d) = &png_dir {
                                            let out = d.join(format!("{name}.png"));
                                            img.save(&out)?;
                                            row["png"] = out.display().to_string().into();
                                        }
                                    }
                                    Err(e) => {
                                        row["observed"] = "render_error".into();
                                        row["error"] = e.to_string().into();
                                    }
                                }
                            }
                        }
                        // Agreement between the source's claim and what loading reported.
                        // A static "skipped" that loads with no loss-report entry is a
                        // silent drop: the loader did not count it.
                        row["agree"] = matches!(
                            (row["static"].as_str(), row["observed"].as_str()),
                            (Some("drawn" | "silent"), Some("loaded"))
                                | (Some("approximated"), Some("approximated"))
                                | (Some("skipped"), Some("skipped" | "ignored"))
                                | (Some("conditional"), _)
                        )
                        .into();
                        row["vvl"] = x3d_render::validation::row_block(&x3d_render::validation::since(mark));
                    }
                }
                rows.push(row);
            }
            let mut tally = std::collections::BTreeMap::<String, usize>::new();
            for r in &rows {
                *tally.entry(r["static"].as_str().unwrap_or("?").to_owned()).or_default() += 1;
            }
            let out = serde_json::json!({
                "schema": "x3d-wgpu-coverage/1", "format": "x3d", "renderer": "x3d.wgpu",
                "gpu": gpu.as_ref().map(x3d_render::Gpu::describe),
                "static_tally": tally, "nodes": rows,
                "api_validation": x3d_render::validation::receipt_block(&x3d_render::validation::since(0)),
            });
            let text = serde_json::to_string_pretty(&out)?;
            match json {
                Some(p) => std::fs::write(p, text)?,
                None => println!("{text}"),
            }
            Ok(())
        }
        Command::Info { file, shapes, load_all_inlines } => {
            let t0 = Instant::now();
            let opts = LoadOptions { load_all_inlines, ..Default::default() };
            let scene = x3d_scene::load_with(&file, &opts).with_context(|| format!("loading {}", file.display()))?;
            println!("── {} ── loaded in {:.0} ms\n{}", file.display(), t0.elapsed().as_secs_f64() * 1e3, scene.report);
            let b = scene.bounds();
            if !b.is_empty() {
                println!("bounds {:.3} … {:.3} (size {:.3})", b.min, b.max, b.size());
            }
            for (i, vp) in scene.viewpoints.iter().enumerate() {
                println!("viewpoint {i}: {:?} at {:.2}", vp.description, vp.position);
            }
            if let Some(r) = x3d_scene::sound::Room::of(&scene) {
                println!(
                    "acoustic room: RT60 {:.2} s, reverb level {:.2} ({:.0} m³, {:.0} m² of AcousticProperties surfaces)",
                    r.rt60, r.wet, r.volume, r.area
                );
            }
            if shapes {
                for d in &scene.draws {
                    let m = &d.material;
                    let kind = match (m.unlit, m.pbr.is_some()) {
                        (true, _) => "unlit",
                        (false, true) => "physical",
                        (false, false) => "classic",
                    };
                    println!(
                        "  {:<40} {:>7} {:<9?} {:<8} {} tex  centre {:.1}",
                        d.mesh.label,
                        d.mesh.primitive_count(),
                        d.mesh.topology,
                        kind,
                        m.textures.slots().iter().flatten().count(),
                        d.world_bounds().center()
                    );
                }
            }
            Ok(())
        }
        Command::Shaders { file, show } => {
            let scene = x3d_scene::load(&file).with_context(|| format!("loading {}", file.display()))?;
            let mut failed = 0;
            for (i, shader) in scene.shaders.iter().enumerate() {
                // A shader drawn on a PointSet needs the sprite version.
                let sprites = scene
                    .draws
                    .iter()
                    .any(|d| d.material.shader == Some(i as u32) && d.mesh.topology == x3d_scene::Topology::Points);
                match x3d_render::custom::compile(shader, sprites) {
                    Ok(c) => {
                        let names: Vec<&str> = c.block.members.iter().map(|m| m.name.as_str()).collect();
                        println!(
                            "✔ {}{}: {} uniforms ({})",
                            shader.label,
                            if sprites { " [sprites]" } else { "" },
                            names.len(),
                            names.join(", ")
                        );
                        if show {
                            println!(
                                "--- vertex ---\n{}\n--- fragment ---\n{}",
                                c.translated.vertex, c.translated.fragment
                            );
                        }
                    }
                    Err(e) => {
                        failed += 1;
                        println!("✘ {}{}:\n{e}", shader.label, if sprites { " [sprites]" } else { "" });
                    }
                }
            }
            if failed > 0 {
                bail!("{failed} of {} shaders failed", scene.shaders.len());
            }
            Ok(())
        }
        Command::Behaviour { file, targets, ptr, dur_ms, dt_ms, click, output, load_all_inlines } => {
            if !(dt_ms > 0.0 && dur_ms >= 0.0) {
                bail!("--dt-ms must be > 0 and --dur-ms ≥ 0");
            }
            let opts = LoadOptions { load_all_inlines, ..Default::default() };
            let mut scene =
                x3d_scene::load_with(&file, &opts).with_context(|| format!("loading {}", file.display()))?;
            let ptr = match ptr {
                None => serde_json::Value::Array(Vec::new()),
                Some(text) => {
                    let text = match text.strip_prefix('@') {
                        Some(path) => std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?,
                        None => text,
                    };
                    serde_json::from_str(&text).context("--ptr is not JSON")?
                }
            };
            let clicks = click.iter().map(|c| parse_click(c)).collect::<Result<Vec<_>>>()?;
            let targets: Vec<String> = targets.into_iter().filter(|t| !t.is_empty()).collect();
            let mut scripts = x3d_render::scripts::Scripts::new(&scene, file.parent());
            let out = behaviour(&mut scene, &mut scripts, &targets, &ptr, &clicks, dur_ms, dt_ms)?;
            for line in scripts.log() {
                eprintln!("{line}");
            }
            let text = serde_json::to_string(&out)?;
            match output {
                Some(p) => std::fs::write(&p, text).with_context(|| format!("writing {}", p.display()))?,
                None => println!("{text}"),
            }
            Ok(())
        }
        Command::DisSend { address, port, seconds, rate, tracks, raid, volley } => {
            use x3d_scene::dis::raid::Doctrine;
            let raid = raid.then_some(if volley { Doctrine::Volley } else { Doctrine::Layered });
            x3d_render::disnet::send_exercise(&address, port, seconds, rate, tracks, raid)
        }
        Command::Adapters { backend, budget, profile } => {
            let adapters = x3d_render::gpu::list_adapters(backend);
            if adapters.is_empty() {
                bail!("no adapters for {backend:?}");
            }
            for a in adapters {
                println!("{}", x3d_render::gpu::describe(&a));
            }
            if budget {
                let gpu = Gpu::headless_with(backend, profile)?;
                println!("\nbudget on {} (profile {profile:?}):\n{}", gpu.describe(), gpu.budget);
            }
            Ok(())
        }
    }
}

/// `Door@588.2` → a click on `Door` 0.5882 s after loading.
/// `--viewpoint N` names a Viewpoint the scene has. A wrong number used to fall back to framing
/// the whole scene, which in CI gives a plausible but wrong picture.
fn check_viewpoint(scene: &x3d_scene::Scene, i: usize) -> Result<()> {
    if i < scene.viewpoints.len() {
        return Ok(());
    }
    let list: Vec<String> =
        scene.viewpoints.iter().enumerate().map(|(k, vp)| format!("  {k}: {}", vp.description)).collect();
    if list.is_empty() {
        bail!("viewpoint {i} doesn't exist: the scene has no Viewpoint (leave --viewpoint out to frame it)");
    }
    bail!("viewpoint {i} doesn't exist; the scene has {}:\n{}", list.len(), list.join("\n"))
}

fn parse_click(spec: &str) -> Result<x3d_scene::probe::Click> {
    let (group, ms) = spec.rsplit_once('@').context("a click is DEF@MS, e.g. Button@500")?;
    let ms: f64 = ms.trim().parse().with_context(|| format!("`{ms}` is not a time in ms"))?;
    if group.is_empty() || !ms.is_finite() || ms < 0.0 {
        bail!("a click is DEF@MS with MS ≥ 0, got `{spec}`");
    }
    Ok(x3d_scene::probe::Click { group: group.to_owned(), at: ms / 1e3 })
}

/// One pointer-channel spec (behaviour.json's `kind: mat | vis` channels) → a probe.
fn ptr_probe(p: &serde_json::Value) -> Result<(String, x3d_scene::probe::Probe)> {
    use x3d_scene::probe::Probe;
    let s = |k: &str| p.get(k).and_then(serde_json::Value::as_str);
    let (Some(id), Some(def), Some(field)) = (s("id"), s("def"), s("field")) else {
        bail!("a --ptr entry needs `id`, `def` and `field`: {p}");
    };
    let probe = match s("kind") {
        Some("mat") => Probe::Material {
            def: def.to_owned(),
            emissive: field == "emissiveFactor",
            unlit: s("matType") == Some("UnlitMaterial"),
        },
        Some("vis") => match p.get("eq").and_then(serde_json::Value::as_i64) {
            Some(eq) => Probe::SwitchChild {
                def: def.to_owned(),
                child: i32::try_from(eq)?,
                child_visible: p.get("childVisible").and_then(serde_json::Value::as_bool).unwrap_or(true),
            },
            None => Probe::Visible { def: def.to_owned() },
        },
        other => bail!("--ptr kind must be \"mat\" or \"vis\", got {other:?}"),
    };
    Ok((id.to_owned(), probe))
}

/// Record and format as the judge's rows: `{ t: ms, DEF: { translation,
/// rotation: [x, y, z, angle], quat: [x, y, z, w], scale }, "ptr:ID": { value } }`.
fn behaviour(
    scene: &mut x3d_scene::Scene,
    scripts: &mut x3d_render::scripts::Scripts,
    targets: &[String],
    ptr: &serde_json::Value,
    clicks: &[x3d_scene::probe::Click],
    dur_ms: f64,
    dt_ms: f64,
) -> Result<serde_json::Value> {
    use serde_json::json;
    use x3d_scene::probe::{Probe, Reading, record_with};
    let mut keys: Vec<String> = targets.to_vec();
    let mut probes: Vec<Probe> = targets.iter().map(|d| Probe::Transform { def: d.clone() }).collect();
    for p in ptr.as_array().context("--ptr must be a JSON array")? {
        let (id, probe) = ptr_probe(p)?;
        keys.push(format!("ptr:{id}"));
        probes.push(probe);
    }
    // The Scripts run, and the viewer stands at the bound Viewpoint, as in `render`.
    let rec = record_with(scene, &probes, clicks, dur_ms / 1e3, dt_ms / 1e3, &mut |s, t| {
        s.set_viewer(x3d_render::headless::camera_for(s, None).viewer(1.0));
        scripts.advance(s, t);
    });
    let samples: Vec<serde_json::Value> = (rec.times.iter().zip(&rec.rows))
        .map(|(t, row)| {
            let mut o = serde_json::Map::new();
            o.insert("t".into(), json!(t * 1e3));
            for (key, r) in keys.iter().zip(row) {
                let v = match r {
                    Some(Reading::Trs { translation: a, rotation: q, scale: s }) => {
                        let (axis, angle) = q.to_axis_angle();
                        json!({ "translation": a.to_array(), "rotation": [axis.x, axis.y, axis.z, angle],
                                "quat": q.to_array(), "scale": s.to_array() })
                    }
                    Some(r) => json!({ "value": r.values() }),
                    None => continue,
                };
                o.insert(key.clone(), v);
            }
            serde_json::Value::Object(o)
        })
        .collect();
    // A probe that never read anything: its DEF is not an event-graph node of that kind.
    let missing: Vec<&String> =
        keys.iter().enumerate().filter(|(i, _)| rec.rows.iter().all(|r| r[*i].is_none())).map(|(_, k)| k).collect();
    let names = &scene.animation.names;
    let r = &scene.report;
    Ok(json!({
        "schema": "x3d-wgpu-behaviour/1",
        "engine": "x3d.wgpu",
        "version": env!("CARGO_PKG_VERSION"),
        "clock": "virtual: sample k at exactly k·dt after load; each click at its exact time (press, then release)",
        "dt_ms": dt_ms,
        "dur_ms": dur_ms,
        "samples": samples,
        "clicks": rec.clicks.iter().map(|c| c.at * 1e3).collect::<Vec<_>>(),
        "delivered": rec.clicks.iter().map(|c| json!({ "group": c.group, "at_ms": c.at * 1e3,
            "sensors": c.sensors.iter().map(|&i| names[i as usize].as_str()).collect::<Vec<_>>() })).collect::<Vec<_>>(),
        "missing": missing,
        "routes": r.stats.routes,
        "report": { "ignored": r.ignored, "approximated": r.approximated, "unsupported": r.unsupported },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clicks_parse() {
        let c = parse_click("Door@588.25").unwrap();
        assert_eq!((c.group.as_str(), c.at), ("Door", 0.58825));
        assert!(parse_click("Door").is_err());
        assert!(parse_click("@5").is_err());
        assert!(parse_click("Door@-1").is_err());
    }

    #[test]
    fn behaviour_rows_have_the_judge_shape() {
        let mut scene = x3d_scene::parse_str(
            "<X3D><Scene><Transform DEF='Box'><TouchSensor DEF='T'/><Shape><Appearance><Material DEF='M'/>
             </Appearance><Box/></Shape></Transform>
             <TimeSensor DEF='C' cycleInterval='1'/><PositionInterpolator DEF='P' key='0 1' keyValue='0 0 0 1 0 0'/>
             <ScalarInterpolator DEF='F' key='0 1' keyValue='0 1'/>
             <ROUTE fromNode='T' fromField='touchTime' toNode='C' toField='startTime'/>
             <ROUTE fromNode='C' fromField='fraction_changed' toNode='P' toField='set_fraction'/>
             <ROUTE fromNode='C' fromField='fraction_changed' toNode='F' toField='set_fraction'/>
             <ROUTE fromNode='F' fromField='value_changed' toNode='M' toField='transparency'/>
             <ROUTE fromNode='P' fromField='value_changed' toNode='Box' toField='translation'/></Scene></X3D>",
        )
        .unwrap();
        let ptr = serde_json::json!([{ "id": "M.baseColorFactor", "kind": "mat", "def": "M",
                                       "field": "baseColorFactor", "matType": "Material" }]);
        let clicks = [parse_click("Box@500").unwrap()];
        let out = behaviour(
            &mut scene,
            &mut Default::default(),
            &["Box".into(), "Nope".into()],
            &ptr,
            &clicks,
            1000.0,
            250.0,
        )
        .unwrap();
        let rows = out["samples"].as_array().unwrap();
        assert_eq!(rows.len(), 5);
        assert_eq!(rows[3]["t"], 750.0);
        assert_eq!(rows[3]["Box"]["translation"][0], 0.25);
        assert_eq!(rows[3]["Box"]["quat"], serde_json::json!([0.0, 0.0, 0.0, 1.0]));
        assert_eq!(rows[3]["ptr:M.baseColorFactor"]["value"][3], 0.75);
        assert_eq!(out["clicks"], serde_json::json!([500.0]));
        assert_eq!(out["delivered"][0]["sensors"], serde_json::json!(["T"]));
        assert_eq!(out["missing"], serde_json::json!(["Nope"]));
    }

    #[test]
    fn sizes_parse() {
        assert_eq!("800x600".parse::<Size>(), Ok(Size(800, 600)));
        assert_eq!("1920 × 1080".parse::<Size>(), Ok(Size(1920, 1080)));
        assert!("800".parse::<Size>().is_err());
        assert!("0x5".parse::<Size>().is_err());
    }

    #[test]
    fn cli_is_well_formed() {
        // clap checks the whole derive tree for conflicts.
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }
}
