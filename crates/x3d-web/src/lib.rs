//! x3d.wgpu in the browser.
//!
//! The renderer is the same `x3d-render` crate the desktop viewer uses,
//! compiled to WebAssembly. This crate only supplies what a browser needs:
//! a canvas-backed surface, an `async` start-up, and a small JS-facing API
//! (`Viewer`). The page's JavaScript owns the animation loop and the input
//! events and calls [`Viewer::frame`] once per `requestAnimationFrame`.
//!
//! **Backends.** `"webgpu"` asks the browser's WebGPU for an adapter and
//! fails *before touching the canvas* when there is none (WebGL cannot be probed that way), so the page can
//! retry on the same canvas with `"gl"` (wgpu's WebGL2 backend, with the
//! `Profile::Weak` budget: no HDR, no compute culling). A canvas can only
//! ever hold one kind of context, which is why the probe comes first.

#![cfg(target_arch = "wasm32")]

mod dis;
mod net;
use wasm_bindgen::prelude::*;
use x3d_render::headless::camera_for;
use x3d_render::renderer::FrameStats;
use x3d_render::{Gpu, OrbitCamera, Profile, RenderSettings, Renderer, ToneMap};
use x3d_scene::Scene;
use x3d_scene::probe::{Probe, Reading};
use x3d_scene::runtime::{AnimNode, Behaviour};

fn js_err(msg: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&msg.to_string())
}

/// One canvas, one GPU, one scene.
#[wasm_bindgen]
pub struct Viewer {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Gpu,
    renderer: Renderer,
    scene: Scene,
    camera: OrbitCamera,
    /// A transition to a Viewpoint an event bound, in progress (the scene's view rig leads it).
    glide: x3d_render::headless::Glide,
    settings: RenderSettings,
    backend: &'static str,
    msaa: u32,
    /// The clock of the last frame: a click lands then.
    now: f64,
    /// Rigid body physics (X3D RigidBodyCollection), stepped in `frame`.
    physics: x3d_physics::Physics,
    /// The scene's ECMAScript Scripts, run in `frame`.
    scripts: x3d_render::scripts::Scripts,
    /// What the page watches: a probe with its event-graph index, and its TimeSensor's.
    watched: Vec<(Probe, Option<u32>, Option<u32>)>,
    stats: FrameStats,
    /// Particle-mesh gravity in a periodic box, apart from the scene.
    pm: Option<x3d_render::pm::ParticleMesh>,
    /// Truth mode: the path tracer drawing instead of the rasterizer.
    truth: Option<Truth>,
    denoise: bool,
    show: Option<x3d_scene::dis::show::Show>,
    net: Option<x3d_scene::net::Book>,
}

/// The live path tracer (as x3d-view's truth mode): the scene as it was when truth mode started.
struct Truth {
    tracer: x3d_render::pathtrace::PathTracer,
    blit: x3d_render::pathtrace::Blit,
    taken: Option<(glam::Mat4, x3d_render::pathtrace::TruthOptions)>,
    scene_headlight: bool,
    per_frame: u32,
    last: f64,
}

/// Samples per pixel after which truth mode stops tracing.
const TRUTH_MAX_SPP: u32 = 4096;

fn index_of(scene: &Scene, name: &str) -> Option<u32> {
    scene.animation.names.iter().position(|n| n == name).map(|i| i as u32)
}

/// Floats per watched channel in [`Viewer::readings`].
const STRIDE: usize = 12;

#[wasm_bindgen(start)]
pub fn start() {
    std::panic::set_hook(Box::new(|info| web_sys::console::error_1(&JsValue::from_str(&info.to_string()))));
}

#[wasm_bindgen]
impl Viewer {
    /// `backend`: `"webgpu"` or `"gl"`. Rejects (without using the canvas) when
    /// the browser has no adapter for it.
    pub async fn create(canvas: web_sys::HtmlCanvasElement, backend: String) -> Result<Viewer, JsValue> {
        let (backends, profile, name): (wgpu::Backends, Profile, &'static str) = match backend.as_str() {
            "webgpu" => (wgpu::Backends::BROWSER_WEBGPU, Profile::Auto, "WebGPU"),
            "gl" => (wgpu::Backends::GL, Profile::Weak, "WebGL2 (wgpu GL backend)"),
            other => return Err(js_err(format!("unknown backend {other:?}, use \"webgpu\" or \"gl\""))),
        };
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = backends;
        let instance = wgpu::Instance::new(desc);
        // WebGPU: probe first, so "no adapter" leaves the canvas untouched. (WebGL has
        // no adapter without a canvas: its GL context is created from the surface.)
        if backend == "webgpu" {
            instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .map_err(|e| js_err(format!("no {name} adapter: {e}")))?;
        }

        let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone())).map_err(js_err)?;
        let gpu = Gpu::new(instance, x3d_render::Backend::Auto, profile, Some(&surface)).await.map_err(js_err)?;

        let caps = surface.get_capabilities(&gpu.adapter);
        let first = *caps.formats.first().ok_or_else(|| js_err("the canvas offers no surface formats"))?;
        // Our shader writes display-ready values: prefer a non-sRGB format.
        let format = caps.formats.iter().copied().find(|f| !f.is_srgb()).unwrap_or(first);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: Default::default(),
            width: canvas.width().max(1),
            height: canvas.height().max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&gpu.device, &config);
        let msaa = 4;
        let renderer = Renderer::new(&gpu, format, msaa);
        let scene = x3d_scene::parse_str("<X3D version='4.0'><Scene/></X3D>").map_err(js_err)?;
        let camera = camera_for(&scene, None);
        Ok(Viewer {
            surface,
            config,
            gpu,
            renderer,
            scene,
            camera,
            glide: None,
            settings: RenderSettings::default(),
            backend: name,
            msaa,
            now: 0.0,
            physics: x3d_physics::Physics::new(&Scene::default()),
            scripts: x3d_render::scripts::Scripts::default(),
            watched: Vec::new(),
            stats: FrameStats::default(),
            pm: None,
            truth: None,
            denoise: true,
            show: None,
            net: None,
        })
    }

    /// Hand over a file the scene names (e.g. a `GaussianSplats url` .spz) before `load_scene`.
    pub fn provide_file(&mut self, name: &str, bytes: Vec<u8>) {
        x3d_scene::spz::provide(name, bytes);
    }

    /// Splats drawn as 3D Gaussians, and the highest SH degree, in the loaded scene.
    pub fn splat_info(&self) -> Vec<u32> {
        let n: usize = self.scene.splats.iter().map(|s| s.position.len()).sum();
        let d = self.scene.splats.iter().map(|s| s.sh_degree).max().unwrap_or(0);
        vec![n as u32, u32::from(d)]
    }

    /// Where the GaussianSplats `DEF`ed `def` sits: its Transform's world matrix applied to the cloud's own centre (the
    /// per-axis median of its positions), then its splat count: [x, y, z, n]. Empty when no cloud has that DEF.
    pub fn splat_place(&self, def: &str) -> Vec<f32> {
        let Some(s) = self.scene.splats.iter().find(|s| s.def == def) else { return Vec::new() };
        if s.position.is_empty() {
            return Vec::new();
        }
        let median = |k: usize| {
            let mut v: Vec<f32> = s.position.iter().map(|p| p[k]).collect();
            let m = v.len() / 2;
            *v.select_nth_unstable_by(m, f32::total_cmp).1
        };
        let c = glam::Vec3::new(median(0), median(1), median(2));
        let w = self.scene.nodes[s.node as usize].world.transform_point3(c);
        vec![w.x, w.y, w.z, s.position.len() as f32]
    }

    /// The loaded scene's X3D 4 Sound graphs as JSON (see `x3d_scene::sound::to_json`), for `web/sound.mjs`.
    pub fn sound_graph(&self) -> String {
        x3d_scene::sound::to_json(&self.scene.sounds)
    }

    /// Sound fields that events changed since the last call (ROUTEs and Scripts writing a Gain's `gain`,
    /// an OscillatorSource's `frequency`…), as JSON `[["DEF","field","value"],…]`, latest value per field.
    /// `web/sound.mjs` applies them to the Web Audio nodes it built from `sound_graph`.
    pub fn sound_events(&mut self) -> String {
        x3d_scene::sound::events_json(&self.scene.take_sound_events())
    }

    /// The room the scene's AcousticProperties surfaces enclose, as JSON (`{"rt60", "wet", "volume",
    /// "area"}` or `null`; see `x3d_scene::sound::Room`), for `web/sound.mjs`'s reverb.
    pub fn sound_room(&self) -> String {
        x3d_scene::sound::Room::json(x3d_scene::sound::Room::of(&self.scene))
    }

    /// How each sound graph reaches the listener through the AcousticProperties surfaces, in `sound_graph`
    /// order: 1 + 5 × [`x3d_scene::sound::MAX_ECHOES`] floats each, the direct path's transmission, then per
    /// echo its delay (s), gain and image position xyz (unused echoes are 0). Empty without acoustic surfaces.
    pub fn sound_paths(&self) -> Vec<f32> {
        use x3d_scene::sound::{MAX_ECHOES, listener, paths};
        if self.scene.acoustics.is_empty() {
            return Vec::new();
        }
        let ear = listener(&self.scene, self.camera.eye());
        let mut out = Vec::with_capacity(self.scene.sounds.len() * (1 + 5 * MAX_ECHOES));
        for g in &self.scene.sounds {
            let (p, _) = g.pose(self.scene.nodes[g.node as usize].world);
            let at = paths(&self.scene, p, ear);
            out.push(at.transmission);
            for i in 0..MAX_ECHOES {
                match at.echoes.get(i) {
                    Some(e) => out.extend_from_slice(&[e.delay, e.gain, e.image.x, e.image.y, e.image.z]),
                    None => out.extend_from_slice(&[0.0; 5]),
                }
            }
        }
        out
    }

    /// Each sound graph's world pose now, 6 floats each (location xyz, direction xyz), in `sound_graph` order;
    /// then the listener (the camera): eye xyz, forward xyz, up xyz.
    pub fn sound_poses(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.scene.sounds.len() * 6 + 9);
        for g in &self.scene.sounds {
            let (p, d) = g.pose(self.scene.nodes[g.node as usize].world);
            out.extend_from_slice(&[p.x, p.y, p.z, d.x, d.y, d.z]);
        }
        let (e, f) = (self.camera.eye(), self.camera.forward());
        let up = f.cross(glam::Vec3::Y).cross(f).normalize_or(glam::Vec3::Y);
        out.extend_from_slice(&[e.x, e.y, e.z, f.x, f.y, f.z, up.x, up.y, up.z]);
        out
    }

    /// The browser took the GPU device away (a GPU process crash, a driver reset, a shader that ran too
    /// long). Everything made from it is dead: the page should drop this Viewer and create a new one.
    pub fn device_lost(&self) -> bool {
        self.gpu.is_lost()
    }

    /// Replace the scene with X3D (XML encoding) text. Returns a one-line
    /// summary; a parse error comes back as the rejection, with its line.
    pub fn load_scene(&mut self, xml: &str) -> Result<String, JsValue> {
        self.check_device()?;
        let mut scene = x3d_scene::parse_str(xml).map_err(js_err)?;
        // The scene runs NavigationInfo transitions; the camera follows them (follow_viewpoint).
        scene.drive_viewer();
        scene.advance(0.0);
        self.glide = None;
        self.renderer.set_scene(&scene);
        self.camera = camera_for(&scene, None);
        let st = scene.report.stats;
        let line = format!(
            "{} tris, {} line segments, {} ROUTEs",
            st.triangles,
            st.line_segments,
            scene.animation.routes.len()
        );
        self.physics = x3d_physics::Physics::new(&scene);
        self.scripts = x3d_render::scripts::Scripts::new(&scene, None);
        self.scene = scene;
        self.now = 0.0;
        self.watched.clear();
        self.truth = None;
        self.show = None;
        Ok(line)
    }

    /// Draw one frame; `seconds` is the animation clock.
    pub fn frame(&mut self, seconds: f64) -> Result<(), JsValue> {
        self.check_device()?;
        self.now = seconds;
        self.renderer.advance_particles(&self.scene, seconds);
        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        if self.scene.animation.is_empty() && self.physics.is_empty() && self.scene.follows_viewer() {
            // Nothing runs, but Billboards follow the camera.
            if self.scene.set_view(self.camera.viewer(aspect), self.config.width, self.config.height) {
                let changes = x3d_scene::runtime::Changes { transforms: true, ..Default::default() };
                self.renderer.update(&self.scene, &changes);
            }
        }
        if !self.scene.animation.is_empty() || !self.physics.is_empty() {
            let turned = self.scene.set_view(self.camera.viewer(aspect), self.config.width, self.config.height);
            let mut changes = self.scripts.advance(&mut self.scene, seconds);
            changes.transforms |= turned;
            if self.physics.step_to(&mut self.scene, seconds) {
                changes.transforms = true;
                changes.lights = true;
            }
            // A ROUTEd set_bind moved the Viewpoint stack: the camera goes there, by the NavigationInfo's
            // transition.
            x3d_render::headless::follow_viewpoint(&self.scene, changes.viewpoint, &mut self.camera, &mut self.glide);
            self.renderer.update(&self.scene, &changes);
        }
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            _ => {
                self.surface.configure(&self.gpu.device, &self.config);
                return Ok(());
            }
        };
        let view = frame.texture.create_view(&Default::default());
        if self.truth.is_some() {
            self.draw_truth(&view, seconds);
        } else {
            self.stats =
                self.renderer.render(&view, (self.config.width, self.config.height), &self.camera, &self.settings);
        }
        self.gpu.queue.present(frame);
        Ok(())
    }

    /// A click on the TouchSensor `DEF`ed `def`, or on the geometry of the node of that name, at the last frame's time.
    /// Returns how many TouchSensors it reached.
    pub fn click(&mut self, def: &str) -> u32 {
        let named = index_of(&self.scene, def).filter(|&i| {
            matches!(
                self.scene.animation.nodes.get(i as usize),
                Some(AnimNode::Behaviour(Behaviour::TouchSensor { .. }))
            )
        });
        let sensors = named.map_or_else(|| self.scene.touch_sensors(def), |i| vec![i]);
        let changes = self.scene.click(&sensors, self.now);
        self.renderer.update(&self.scene, &changes);
        sensors.len() as u32
    }

    /// The current points of the Coordinate `DEF`ed `def` that a CoordinateInterpolator drives, as x y z triples in
    /// the Coordinate's own order (empty if no CoordinateInterpolator drives it). Call right after `frame(t)` to read
    /// the shape at that time: for a looping TimeSensor, fraction = fract(t / cycleInterval).
    pub fn read_coords(&self, def: &str) -> Vec<f32> {
        self.scene
            .morphs
            .iter()
            .find(|m| m.def == def)
            .map_or_else(Vec::new, |m| m.points.iter().flat_map(glam::Vec3::to_array).collect())
    }

    /// The event-graph index of the node `DEF`ed `def`, or −1 (no ROUTE names it): the handle the live edits below take.
    pub fn handle(&self, def: &str) -> i32 {
        index_of(&self.scene, def).map_or(-1, |i| i as i32)
    }

    /// Live edit: translation (3), rotation quaternion (4) and scale (3) of many Transforms, 10 floats a handle, as one
    /// update of the world matrices and the GPU. Returns how many handles it reached.
    pub fn set_trs(&mut self, handles: &[i32], values: &[f32]) -> u32 {
        use x3d_scene::runtime::Value;
        let (mut all, mut reached) = (x3d_scene::runtime::Changes::default(), 0);
        for (&h, v) in handles.iter().zip(values.chunks_exact(10)) {
            let Ok(h) = u32::try_from(h) else { continue };
            let q = glam::Quat::from_xyzw(v[3], v[4], v[5], v[6]).normalize();
            let edits = [
                ("translation", Value::Vec3(glam::Vec3::new(v[0], v[1], v[2]))),
                ("rotation", Value::Rotation(q)),
                ("scale", Value::Vec3(glam::Vec3::new(v[7], v[8], v[9]))),
            ];
            let mut hit = false;
            for (field, value) in edits {
                hit |= self.scene.set_field(h, field, value).transforms;
            }
            all.transforms |= hit;
            reached += u32::from(hit);
        }
        self.scene.finish_edits(&all);
        self.renderer.update(&self.scene, &all);
        reached
    }

    /// Live edit: base colour (3), emissive colour (3), metallic and roughness of many PhysicalMaterials, 8 floats a handle.
    pub fn set_materials(&mut self, handles: &[i32], values: &[f32]) -> u32 {
        use x3d_scene::runtime::Value;
        let (mut all, mut reached) = (x3d_scene::runtime::Changes::default(), 0);
        for (&h, v) in handles.iter().zip(values.chunks_exact(8)) {
            let Ok(h) = u32::try_from(h) else { continue };
            let edits = [
                ("baseColor", Value::Vec3(glam::Vec3::new(v[0], v[1], v[2]))),
                ("emissiveColor", Value::Vec3(glam::Vec3::new(v[3], v[4], v[5]))),
                ("metallic", Value::Float(v[6])),
                ("roughness", Value::Float(v[7])),
            ];
            let mut hit = false;
            for (field, value) in edits {
                hit |= self.scene.set_field(h, field, value).materials;
            }
            all.materials |= hit;
            reached += u32::from(hit);
        }
        self.renderer.update(&self.scene, &all);
        reached
    }

    /// Live edit, as an SAI client's `setValue`: one field of many nodes, with `width` floats a handle in `values`.
    /// `width` picks the field type: 0 SFBool (non-zero is TRUE), 1 SFFloat (an SFInt32 field such as `whichChoice`
    /// takes it too), 2 SFVec2f, 3 SFVec3f / SFColor, 4 SFRotation (axis x y z, angle). Any field the event graph
    /// takes works: a light's `intensity`, `color` or `on`, a material's `emissiveColor` or `transparency`, a Switch's
    /// `whichChoice`, a ComposedShader uniform, a Transform's `translation`. A node needs an event-graph handle
    /// ([`Viewer::handle`]): a ROUTE, or its DEF in a `MetadataString name='sync'`. Returns how many handles took it.
    pub fn set_field(&mut self, handles: &[i32], field: &str, width: u32, values: &[f32]) -> u32 {
        use x3d_scene::runtime::Value;
        let w = width.max(1) as usize;
        let (mut all, mut reached) = (x3d_scene::runtime::Changes::default(), 0);
        for (&h, v) in handles.iter().zip(values.chunks_exact(w)) {
            let Ok(h) = u32::try_from(h) else { continue };
            let value = match width {
                0 => Value::Bool(v[0] != 0.0),
                1 => Value::Float(v[0]),
                2 => Value::Vec2(glam::Vec2::new(v[0], v[1])),
                3 => Value::Vec3(glam::Vec3::new(v[0], v[1], v[2])),
                4 => Value::Rotation(glam::Quat::from_axis_angle(
                    glam::Vec3::new(v[0], v[1], v[2]).normalize_or(glam::Vec3::Y),
                    v[3],
                )),
                _ => continue,
            };
            let c = self.scene.set_field(h, field, value);
            reached += u32::from(c.any());
            all.merge(c);
        }
        if all.any() {
            self.scene.finish_edits(&all);
            self.renderer.update(&self.scene, &all);
        }
        reached
    }

    /// Put the camera somewhere: orbit target, distance, yaw and pitch in radians (as x3d-render's orbit camera).
    pub fn set_camera(&mut self, x: f32, y: f32, z: f32, distance: f32, yaw: f32, pitch: f32) {
        self.camera.target = glam::Vec3::new(x, y, z);
        self.camera.distance = distance.max(1e-3);
        self.camera.yaw = yaw;
        self.camera.pitch = pitch;
    }

    /// Watch channels, one per line, tab separated: the TimeSensor's DEF, then
    /// `trs DEF translation|rotation|scale`, `mat DEF base|emissive lit|unlit`,
    /// `switch DEF child` or `visible DEF`.
    /// Returns how many of them this scene's event graph has.
    pub fn watch(&mut self, spec: &str) -> u32 {
        self.watched = (spec.lines())
            .filter_map(|line| {
                let f: Vec<&str> = line.split('\t').collect();
                let def = (*f.get(2)?).to_string();
                let third = f.get(3).copied().unwrap_or("");
                let probe = match f[1] {
                    "mat" => Probe::Material { def, emissive: third == "emissive", unlit: f.get(4) == Some(&"unlit") },
                    "switch" => Probe::SwitchChild { def, child: third.parse().ok()?, child_visible: true },
                    "visible" => Probe::Visible { def },
                    _ => Probe::Transform { def },
                };
                let at = index_of(&self.scene, probe.def());
                Some((probe, at, index_of(&self.scene, f[0])))
            })
            .collect();
        self.watched.iter().filter(|(_, at, _)| at.is_some()).count() as u32
    }

    /// The watched channels now, 12 floats each: clock fraction (−1 = not running), 1 if it
    /// could be read, then translation (3) rotation quaternion (4) scale (3), or a colour or 0/1.
    pub fn readings(&self) -> Vec<f32> {
        let nodes = &self.scene.animation.nodes;
        let mut out = Vec::with_capacity(self.watched.len() * STRIDE);
        for (probe, at, clock) in &self.watched {
            let fraction = match clock.and_then(|c| nodes.get(c as usize)) {
                Some(AnimNode::Behaviour(Behaviour::TimeSensor { cycle, looping, start, active: true, .. })) => {
                    let f =
                        (x3d_scene::runtime::LOAD_TIME + self.now - start.max(x3d_scene::runtime::LOAD_TIME)) / cycle;
                    if *looping { f.rem_euclid(1.0) as f32 } else { f.clamp(0.0, 1.0) as f32 }
                }
                _ => -1.0,
            };
            let mut row = [0.0f32; STRIDE];
            row[0] = fraction;
            match at.and_then(|i| nodes.get(i as usize)).and_then(|n| probe.read_at(n, &self.scene)) {
                Some(Reading::Trs { translation, rotation, scale }) => {
                    row[1] = 1.0;
                    row[2..5].copy_from_slice(&translation.to_array());
                    row[5..9].copy_from_slice(&rotation.to_array());
                    row[9..12].copy_from_slice(&scale.to_array());
                }
                Some(Reading::Value(v, _)) => {
                    row[1] = 1.0;
                    row[2..6].copy_from_slice(&v);
                }
                None => {}
            }
            out.extend_from_slice(&row);
        }
        out
    }

    /// Truth mode on or off: the path tracer (compute shaders, so WebGPU only) draws instead of the rasterizer, from
    /// the scene as it is now; samples pile up while the camera rests. Returns "" or why it could not start.
    pub fn set_truth(&mut self, on: bool) -> String {
        if !on {
            self.truth = None;
            return String::new();
        }
        if !self.renderer.budget().gpu_cull {
            return "truth mode needs compute shaders, which this backend does not offer".into();
        }
        let size = x3d_render::pathtrace::live_size(&self.gpu.device, (self.config.width, self.config.height));
        let tracer = match x3d_render::pathtrace::PathTracer::new(
            &self.gpu.device,
            &self.gpu.queue,
            &self.scene,
            self.camera.eye(),
            size,
        ) {
            Ok(tracer) => tracer,
            // The scene is larger than this device's storage bindings allow: say which buffer, as x3d-view does.
            Err(why) => return why,
        };
        self.truth = Some(Truth {
            tracer,
            blit: x3d_render::pathtrace::Blit::new(&self.gpu.device, self.config.format),
            taken: None,
            scene_headlight: self.scene.headlight,
            per_frame: 1,
            last: self.now,
        });
        String::new()
    }

    /// The à-trous denoiser over truth-mode pictures.
    pub fn set_denoise(&mut self, on: bool) {
        self.denoise = on;
    }

    /// [samples per pixel so far, trace width, trace height], or empty when truth mode is off.
    pub fn truth_info(&self) -> Vec<u32> {
        self.truth.as_ref().map_or_else(Vec::new, |t| {
            let (w, h) = t.tracer.size();
            vec![t.tracer.samples(), w, h]
        })
    }

    /// GPU milliseconds of each pass in `x3d_render::timing::PASSES` order (shadow, cull, scene, bloom, tone map,
    /// splats), −1 where the pass did not run or the adapter has no timestamp queries.
    pub fn gpu_passes(&self) -> Vec<f32> {
        let g = self.stats.gpu;
        (0..x3d_render::timing::PASSES.len()).map(|i| g.and_then(|t| t[i]).map_or(-1.0, |ms| ms as f32)).collect()
    }

    /// [draw calls, draws that shared another's call, culled, lights, particles, CPU ms, GPU scene ms or −1].
    pub fn stats(&self) -> Vec<f32> {
        let s = &self.stats;
        let gpu = s.gpu.and_then(|g| g[x3d_render::timing::SCENE]).map_or(-1.0, |ms| ms as f32);
        vec![
            s.draw_calls as f32,
            s.instanced as f32,
            s.culled as f32,
            s.lights as f32,
            s.particles as f32,
            s.cpu_ms,
            gpu,
        ]
    }

    /// Gravity on the GaussianSplats that carry masses: `steps` leapfrog steps of `dt` (G = 1). Returns the bodies moved.
    pub fn nbody_step(&mut self, dt: f32, steps: u32) -> u32 {
        let Some((s, device, queue)) = self.renderer.splats_mut() else { return 0 };
        s.step(device, queue, dt, steps);
        s.bodies()
    }

    /// Ask for a copy of the bodies; [`Viewer::nbody_poll`] returns it some frames later.
    pub fn nbody_request(&mut self) -> bool {
        self.renderer.splats_mut().is_some_and(|(s, device, queue)| s.request(device, queue))
    }

    /// Positions (x, y, z, mass) then velocities (x, y, z, 0) of every body; empty until the copy has arrived.
    pub fn nbody_poll(&mut self) -> Vec<f32> {
        self.renderer.splats_mut().and_then(|(s, _, _)| s.poll()).unwrap_or_default()
    }

    /// Start particle-mesh gravity on an `n`³ grid in a periodic box of side `box_len`, one particle per cell.
    /// `x` and `p` are 3 floats per particle. Returns an empty string, or why it could not start.
    pub fn pm_create(&mut self, n: u32, box_len: f32, x: &[f32], p: &[f32]) -> String {
        match x3d_render::pm::ParticleMesh::new(&self.gpu.device, &self.gpu.queue, n, box_len, x, p) {
            Ok(pm) => {
                self.pm = Some(pm);
                String::new()
            }
            Err(e) => e,
        }
    }

    /// One kick-drift-kick step: the two kick coefficients (Poisson constant times time weight) and the drift factor.
    pub fn pm_step(&mut self, kick0: f32, kick1: f32, drift: f32) -> bool {
        let Some(pm) = &mut self.pm else { return false };
        pm.step(&self.gpu.device, &self.gpu.queue, [kick0, kick1], drift);
        true
    }

    /// Ask for positions then momenta (4 floats each); [`Viewer::pm_poll`] returns them some frames later.
    pub fn pm_request(&mut self) -> bool {
        let Some(pm) = &mut self.pm else { return false };
        pm.request(&self.gpu.device, &self.gpu.queue, false)
    }

    pub fn pm_poll(&mut self) -> Vec<f32> {
        self.pm.as_mut().and_then(x3d_render::pm::ParticleMesh::poll).unwrap_or_default()
    }

    pub fn pm_free(&mut self) {
        self.pm = None;
    }

    /// Spatial Glass panels, 28 floats each (centre, right×width, up×height, size/radius/frost, tint, kind/glow/border/fill,
    /// hover/blur/shadow/pressed), drawn over the scene each frame until replaced. Needs tone mapping or bloom on.
    pub fn glass_panels(&mut self, data: &[f32]) {
        let (g, d, q) = self.renderer.glass_mut();
        g.set_panels(d, q, data);
    }

    /// Glass text quads, 20 floats each (centre, right, up, atlas uv rect, colour multiplier).
    pub fn glass_texts(&mut self, data: &[f32]) {
        let (g, d, q) = self.renderer.glass_mut();
        g.set_texts(d, q, data);
    }

    /// One mip level of the text atlas, RGBA8 straight alpha; level 0 first (it sizes the texture).
    pub fn glass_atlas(&mut self, width: u32, height: u32, level: u32, levels: u32, rgba: &[u8]) {
        let (g, d, q) = self.renderer.glass_mut();
        g.set_atlas(d, q, width, height, level, levels, rgba);
    }

    /// Rim colour (3), glow colour (3), then two fingertips (xyz, strength): 14 floats.
    pub fn glass_style(&mut self, v: &[f32]) {
        let (g, _, _) = self.renderer.glass_mut();
        if v.len() >= 14 {
            g.rim = [v[0], v[1], v[2]];
            g.glow = [v[3], v[4], v[5]];
            g.fingers = [[v[6], v[7], v[8], v[9]], [v[10], v[11], v[12], v[13]]];
        }
    }

    pub fn supports_splats(&self) -> bool {
        self.renderer.splats().is_some()
    }

    pub fn supports_particles(&self) -> bool {
        self.renderer.supports_particles()
    }

    /// What this engine could not draw in the scene, one per line.
    pub fn losses(&self) -> String {
        self.scene.report.unsupported.iter().map(|(k, n)| format!("{n} × {k}")).collect::<Vec<_>>().join("\n")
    }

    /// Call when the canvas's pixel size changed.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width.max(1);
        self.config.height = height.max(1);
        self.surface.configure(&self.gpu.device, &self.config);
    }

    /// A pointer event at canvas pixel (`x`, `y`) (the canvas's own pixels, y down): `kind` 0 = button down,
    /// 1 = move, 2 = button up. TouchSensor, PlaneSensor, CylinderSensor and SphereSensor answer at the last
    /// frame's time. Returns true when a sensor is under the pointer or holds it, so the page should not orbit.
    pub fn pointer(&mut self, x: f32, y: f32, kind: u32) -> bool {
        use x3d_scene::pointer::PointerKind;
        if !self.scene.has_pointer_sensors() {
            return false;
        }
        let kind = match kind {
            0 => PointerKind::Down,
            2 => PointerKind::Up,
            _ => PointerKind::Move,
        };
        let (origin, dir) = self.camera.pixel_ray(x, y, self.config.width as f32, self.config.height as f32);
        let p = self.scene.pointer(origin, dir, kind, self.now);
        if p.changes.any() {
            self.renderer.update(&self.scene, &p.changes);
        }
        p.captured
    }

    /// A click at pixel (x, y): if it lands inside an Anchor, follow it. A `#name` link binds that Viewpoint
    /// here and returns ""; any other link comes back for the page to follow (a relative X3D file to load, a
    /// web page to open; the scene is parsed from text here, so links are left as written). Returns "" when
    /// the click met no Anchor.
    pub fn anchor(&mut self, x: f32, y: f32) -> String {
        let (origin, dir) = self.camera.pixel_ray(x, y, self.config.width as f32, self.config.height as f32);
        let Some(a) = self.scene.anchor_at(origin, dir).cloned() else { return String::new() };
        match a.links.first() {
            Some(x3d_scene::Link::Viewpoint(name)) => {
                if let Some(i) = self.scene.viewpoint_named(name) {
                    self.camera = camera_for(&self.scene, Some(i));
                    self.scene.bind_viewpoint(i);
                }
                String::new()
            }
            Some(x3d_scene::Link::File { path, viewpoint }) => {
                let mut u = path.display().to_string();
                if let Some(v) = viewpoint {
                    u = format!("{u}#{v}");
                }
                u
            }
            Some(x3d_scene::Link::Web(u)) => u.clone(),
            None => String::new(),
        }
    }

    /// Put the camera at the Viewpoint `DEF`ed `name` (a page's viewpoint buttons). False when the scene
    /// has no Viewpoint by that name.
    pub fn goto_viewpoint(&mut self, name: &str) -> bool {
        match self.scene.viewpoint_named(name) {
            Some(i) => {
                self.camera = camera_for(&self.scene, Some(i));
                self.scene.bind_viewpoint(i);
                true
            }
            None => false,
        }
    }

    /// A key went down (`down`) or up; `key` is the browser's `KeyboardEvent.key`. KeySensors and StringSensors
    /// answer in the next frame. Returns true when the scene listens to the keyboard (the page should then not
    /// use the key itself).
    pub fn key(&mut self, key: &str, down: bool) -> bool {
        if !self.scene.has_key_sensors() {
            return false;
        }
        match x3d_scene::envsense::Key::from_dom(key) {
            Some(k) => {
                self.scene.key(k, down);
                true
            }
            None => false,
        }
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.camera.orbit(dx, dy);
    }
    pub fn pan(&mut self, dx: f32, dy: f32) {
        self.camera.pan(dx, dy, self.config.height as f32);
    }
    pub fn zoom(&mut self, steps: f32) {
        self.camera.zoom(steps);
    }

    /// `shadows`, `bloom`, `exposure`, `tone_map` (0 off, 1 ACES, 2 AgX),
    /// `cull_back_faces`. The GPU budget may still veto a setting (the page
    /// can read [`Viewer::budget`]).
    pub fn set_option(&mut self, key: &str, value: f64) -> Result<(), JsValue> {
        match key {
            "headlight" => self.settings.headlight = if value < 0.0 { None } else { Some(value != 0.0) },
            "shadows" => self.settings.shadows = value != 0.0,
            "bloom" => self.settings.bloom = value as f32,
            "splat_brightness" | "splat_min_px" => {
                if let Some((s, _, _)) = self.renderer.splats_mut() {
                    *(if key == "splat_min_px" { &mut s.min_px } else { &mut s.brightness }) = value as f32;
                }
            }
            "exposure" => self.settings.exposure = value as f32,
            // Temporal AA and GTAO (WebGPU only: they need float targets and compute).
            "taa" => self.settings.taa = value != 0.0,
            "ao" => self.settings.ao = value as f32,
            "ao_radius" => self.settings.ao_radius = value as f32,
            // Order-independent transparency (WebGPU: float targets).
            "oit" => self.settings.oit = value != 0.0,
            "cull_back_faces" => self.settings.cull_back_faces = value != 0.0,
            // 0 CPU frustum, 1 GPU frustum, 2 GPU frustum + Hi-Z occlusion (compute only; else CPU).
            "cull" => {
                self.settings.cull = match value as i32 {
                    1 => x3d_render::cull::Cull::Gpu,
                    2 => x3d_render::cull::Cull::Occlusion,
                    _ => x3d_render::cull::Cull::Cpu,
                }
            }
            "tone_map" => {
                self.settings.tone_map = match value as i32 {
                    1 => ToneMap::Aces,
                    2 => ToneMap::Agx,
                    _ => ToneMap::Off,
                }
            }
            other => return Err(js_err(format!("unknown option {other:?}"))),
        }
        Ok(())
    }

    /// Which API actually runs, and which adapter, from `adapter.get_info()`.
    pub fn adapter(&self) -> String {
        let i = self.gpu.adapter.get_info();
        format!("{} on {} ({:?}, driver {:?})", self.backend, i.name, i.device_type, i.driver)
    }

    /// What the budget switched on or off, one line.
    pub fn budget(&self) -> String {
        let b = self.renderer.budget();
        format!(
            "tier {:?}; sun shadow {}² x{} cascades; local-light shadow layers {}; HDR/tone map/bloom {}; GPU culling {}; max MSAA {}x (decisions and their sources: Budget in the console)",
            b.tier,
            b.sun_shadow_size,
            b.cascades,
            b.local_shadow_layers,
            if b.hdr { "on" } else { "off" },
            if b.gpu_cull { "on" } else { "off" },
            b.max_msaa
        )
    }

    pub fn sample_count(&self) -> u32 {
        self.renderer.sample_count().min(self.msaa)
    }
}

impl Viewer {
    /// An error instead of a call into a lost device (which panics inside wgpu and leaves the Viewer unusable).
    fn check_device(&self) -> Result<(), JsValue> {
        if self.gpu.is_lost() { Err(JsValue::from_str("GPU device lost: create a new Viewer")) } else { Ok(()) }
    }

    fn draw_truth(&mut self, target: &wgpu::TextureView, seconds: f64) {
        let Some(t) = &mut self.truth else { return };
        let gpu = &self.gpu;
        t.tracer.resize(
            &gpu.device,
            x3d_render::pathtrace::live_size(&gpu.device, (self.config.width, self.config.height)),
        );
        let size = t.tracer.size();
        let options = x3d_render::pathtrace::TruthOptions {
            spp: 0,
            exposure: self.settings.exposure,
            headlight: self.settings.headlight.unwrap_or(t.scene_headlight),
            tone_map: self.settings.tone_map,
            denoise: self.denoise,
            bounces: 8,
        };
        let view_proj = self.camera.projection(size.0 as f32 / size.1.max(1) as f32) * self.camera.view();
        let taken = (view_proj, x3d_render::pathtrace::TruthOptions { denoise: false, ..options });
        if t.taken != Some(taken) {
            t.tracer.reset();
            t.taken = Some(taken);
            t.per_frame = 1;
        }
        let dt = (seconds - t.last) as f32;
        t.last = seconds;
        if dt < 0.025 {
            t.per_frame = (t.per_frame + 1).min(x3d_render::pathtrace::PARAM_SLOTS);
        } else if dt > 0.05 {
            t.per_frame = (t.per_frame / 2).max(1);
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        if t.tracer.samples() < TRUTH_MAX_SPP {
            for _ in 0..t.per_frame {
                t.tracer.record(&gpu.queue, &mut encoder, &self.camera, &options);
            }
        } else {
            t.tracer.record_display(&gpu.queue, &mut encoder, &options);
        }
        if self.denoise {
            t.tracer.denoise(&gpu.queue, &mut encoder, &options);
        }
        t.blit.draw(&gpu.device, &mut encoder, target, &t.tracer.output);
        gpu.queue.submit([encoder.finish()]);
    }
}

impl std::fmt::Debug for Viewer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Viewer")
            .field("backend", &self.backend)
            .field("size", &(self.config.width, self.config.height))
            .finish()
    }
}
