//! The renderer: turns an [`x3d_scene::Scene`] into pixels.
//!
//! 🎨 **One frame, step by step** (see [`Renderer::render`])
//! 1. Write the per-frame uniform (camera matrices, lights).
//! 2. Order the draws: opaque first, then transparent back-to-front.
//! 3. Record one *render pass*: clear colour + depth, then for each draw
//!    set the pipeline (only when it changes), point group 1 at this draw's
//!    slice of the big uniform buffer, bind its vertex/index buffers, draw.
//! 4. Submit the command buffer to the queue. The GPU runs it later.
//!
//! 🎨 **Pipelines** bundle shaders + fixed-function state (topology, culling,
//! blending, depth test). They're expensive to create, so we build each
//! combination once, on first use, and cache it in a `HashMap`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
// 🦀 wasm32-unknown-unknown has no clock in `std`; `web-time` reads the browser's.
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use glam::Vec3;
use wgpu::util::DeviceExt;
use x3d_scene::runtime::{Changes, Value};
use x3d_scene::{Aabb, Background, Draw, Light, LodTag, Mesh, Scene, ShaderSource, SwitchGuard, Topology, Vertex};

use crate::budget::Budget;
use crate::camera::OrbitCamera;
use crate::cull::{self, Cull, GpuCull};
use crate::custom::{self, Primitive, Program};
use crate::gauss::Gauss;
use crate::glass::Glass;
use crate::gpu::Gpu;
use crate::particles::Particles;
use crate::points::Points;
use crate::post::{HDR_FORMAT, Post};
use crate::shadows::{self, ShadowMaps, ShadowPlan};
use crate::splats::Splats;
use crate::textures::{MaterialTextures, TextureCache};
use crate::timing::{self, GpuTimer, PassTimes};
use crate::uniforms::{DrawUniform, FrameUniform, GpuLight, MAX_LIGHTS};
use crate::volume::Volumes;

/// The shader compiled into the binary. `--shader path.wgsl` overrides it.
pub const BUILTIN_SHADER: &str = include_str!("shaders/scene.wgsl");
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// What the fragment shader outputs. Matches the `VIEW_*` constants in WGSL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum DebugView {
    /// X3D lighting (the real picture).
    #[default]
    Lit,
    /// World-space normals as colours (x→red, y→green, z→blue).
    Normals,
    /// Distance from the camera (white = near).
    Depth,
    /// Material or vertex colour, before lighting.
    BaseColor,
    /// Lighting on a plain grey material.
    LightingOnly,
    /// Front faces green, back faces red: a winding-order detector.
    Facing,
    /// Texture coordinates as red (s) and green (t), repeating every unit.
    Uv,
    /// S7 perception: each pixel's colour is the label (`Scene::labels` index + 1) of the front-most
    /// thing there, as 24-bit RGB; 0 = nothing. Splats count where at least half opaque. Needs MSAA 1
    /// and no post-processing (see `perception.rs`).
    ObjectId,
    /// AOV: planar depth (metres along the view axis, not along the ray) as 24-bit fixed point of
    /// `depth / far` in RGB; 0 = nothing. Same rules as `ObjectId` (MSAA 1, no post); see `aov.rs`.
    DepthMetric,
    /// AOV: the world-space shading normal, octahedral, 12 + 12 bits in RGB. Covered pixels are the
    /// ones `DepthMetric` marks; under 0.07 degrees; see `aov.rs`.
    NormalPacked,
}

impl DebugView {
    /// Views whose pixels are data, not a picture: cleared to 0, no sky, glow, rendered textures,
    /// OIT or post, so every covered pixel holds exactly what its front-most opaque surface wrote.
    pub fn is_data(self) -> bool {
        matches!(self, Self::ObjectId | Self::DepthMetric | Self::NormalPacked)
    }

    pub const ALL: [Self; 7] =
        [Self::Lit, Self::Normals, Self::Depth, Self::BaseColor, Self::LightingOnly, Self::Facing, Self::Uv];

    /// Cycle to the next view (wraps around).
    pub fn next(self) -> Self {
        Self::ALL[(self as usize + 1) % Self::ALL.len()]
    }
}

impl fmt::Display for DebugView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // 🦀 `{:?}` of a fieldless enum prints its name; reuse that.
        write!(f, "{self:?}")
    }
}

/// How colours are interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum ColorMode {
    /// Light in display (sRGB) space, like X_ITE does for classic Materials.
    #[default]
    Display,
    /// Decode colours to linear, light, re-encode. Physically nicer falloff.
    Linear,
}

/// The curve that squeezes HDR light into what a screen can show.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum ToneMap {
    /// No curve: values above 1 clip (X_ITE's look).
    #[default]
    Off = 0,
    /// The filmic S-curve most games used for a decade (Narkowicz fit).
    Aces = 1,
    /// Blender's default since 4.0: bright colours drift to white, not to yellow.
    Agx = 2,
}

impl ToneMap {
    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::Aces,
            Self::Aces => Self::Agx,
            Self::Agx => Self::Off,
        }
    }
}

/// Knobs you can flip at runtime.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderSettings {
    pub view: DebugView,
    pub color_mode: ColorMode,
    /// Draw triangle edges only (needs `POLYGON_MODE_LINE`).
    pub wireframe: bool,
    /// `None`: follow the scene's NavigationInfo.
    pub headlight: Option<bool>,
    /// Cull back faces of `solid='true'` geometry (X3D's rule).
    pub cull_back_faces: bool,
    pub show_lines: bool,
    pub show_points: bool,
    /// Multiplies PhysicalMaterial's linear light before display (1 = as X_ITE).
    pub exposure: f32,
    /// Multiplies line widths and point sizes (e.g. 2 on a HiDPI screen).
    pub line_scale: f32,
    /// Tone mapping; anything but `Off` turns on the HDR path (see `post`),
    /// and then `exposure` scales *all* light, not only PhysicalMaterial's.
    pub tone_map: ToneMap,
    /// How much bright light bleeds into its surroundings (0 = no bloom).
    pub bloom: f32,
    /// Linear brightness where bloom starts (soft-kneed).
    pub bloom_threshold: f32,
    /// Shadows from lights with X3D `shadows='true'` (or, if none asks, the
    /// first DirectionalLight): cascades for the sun, maps for spot/point.
    pub shadows: bool,
    /// Frustum culling on the CPU, on the GPU (compute + indirect draws), or off.
    pub cull: Cull,
    /// How EnvironmentLight splits energy between diffuse and specular.
    pub ibl: IblModel,
    /// How linear light becomes display values (PhysicalMaterial and `linear` mode).
    pub encode: Encode,
    /// Draw GaussianSplats without sorting (the "no sort" control of the S6 splat witness).
    pub unsorted_splats: bool,
    /// Temporal anti-aliasing (jittered frames, reprojected history; see `temporal`). HDR path.
    pub taa: bool,
    /// Ground-truth ambient occlusion strength (0 = off, 1 = full; see `temporal`). HDR path.
    pub ao: f32,
    /// AO radius in scene units; 0 picks 4 % of the scene's size.
    pub ao_radius: f32,
    /// GPU point clouds keep only a share of their points where they crowd under a pixel (see `points`).
    pub point_lod: bool,
    /// Weighted-blended order-independent transparency instead of sorting transparent shapes (see
    /// `oit`; needs float render targets).
    pub oit: bool,
}

/// The linear → display curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum Encode {
    /// The sRGB standard: linear toe, then a 2.4 power.
    #[default]
    Srgb,
    /// A plain 1/2.2 power, as X_ITE 16.7.1 writes it.
    Gamma22,
}

/// EnvironmentLight shading models, compared against X_ITE in RESEARCH-ibl.md.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum IblModel {
    /// Diffuse + single-scattering specular, no energy bookkeeping.
    Single = 0,
    /// Diffuse scaled by (1 − specular).
    Split = 1,
    /// Fdez-Agüera 2019 multiple-scattering compensation (default: matches X_ITE).
    #[default]
    Multi = 2,
}

impl RenderSettings {
    /// True when the scene renders to a float target and goes through `post`.
    pub fn hdr(&self) -> bool {
        self.tone_map != ToneMap::Off || self.bloom > 0.0 || self.taa || self.ao > 0.0
    }
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            view: DebugView::Lit,
            color_mode: ColorMode::Display,
            wireframe: false,
            headlight: None,
            cull_back_faces: true,
            show_lines: true,
            show_points: true,
            exposure: 1.0,
            line_scale: 1.0,
            tone_map: ToneMap::Off,
            bloom: 0.0,
            bloom_threshold: 0.8,
            shadows: false,
            cull: Cull::Cpu,
            ibl: IblModel::Multi,
            encode: Encode::Srgb,
            unsorted_splats: false,
            taa: false,
            ao: 0.0,
            ao_radius: 0.0,
            oit: false,
            point_lod: true,
        }
    }
}

/// How many draws one uniform window holds (`BATCH` in WGSL): 48 × 304 bytes stays under WebGL2's 16 KiB.
const BATCH: usize = 48;

/// Numbers for the HUD.
#[derive(Debug, Default, Clone, Copy)]
pub struct FrameStats {
    pub draw_calls: u32,
    /// Draws that shared another's draw call (automatic instancing).
    pub instanced: u32,
    /// Particles moved by the compute pass.
    pub particles: u32,
    /// Volumes ray-marched this frame.
    pub volumes: u32,
    /// Points in the GPU point clouds (before culling).
    pub points_gpu: u32,
    pub pipeline_switches: u32,
    pub lights: u32,
    /// CPU time to record and submit.
    pub cpu_ms: f32,
    /// Draws the CPU frustum test skipped (GPU culling: see `Renderer::gpu_visible`).
    pub culled: u32,
    /// Shadow depth passes rendered.
    pub shadow_passes: u32,
    /// GeneratedCubeMapTexture faces drawn.
    pub cube_faces: u32,
    /// RenderedTexture pictures drawn.
    pub rendered_textures: u32,
    /// GPU milliseconds per pass from timestamp queries (`timing::PASSES`),
    /// for the newest frame whose readback finished; `None` if unsupported.
    pub gpu: Option<PassTimes>,
}

/// Triangle meshes are vertex + index buffers. Lines and points are one
/// buffer of [`Segment`]s, drawn as instanced quads.
#[derive(Debug)]
enum GpuMesh {
    Triangles {
        vertices: wgpu::Buffer,
        indices: wgpu::Buffer,
        index_count: u32,
        solid: bool,
        /// Tangents and texture coordinate sets past the first (vertex buffer 1), when the mesh has them.
        extra: Option<wgpu::Buffer>,
    },
    Wide {
        segments: wgpu::Buffer,
        count: u32,
        topology: Topology,
        /// The raw vertices and indices, for ComposedShaders (which draw
        /// points as sprites and lines as plain lines).
        vertices: wgpu::Buffer,
        indices: wgpu::Buffer,
        index_count: u32,
    },
}

impl GpuMesh {
    fn has_extra(&self) -> bool {
        matches!(self, Self::Triangles { extra: Some(_), .. })
    }

    fn topology(&self) -> Topology {
        match self {
            Self::Triangles { .. } => Topology::Triangles,
            Self::Wide { topology, .. } => *topology,
        }
    }
    fn solid(&self) -> bool {
        matches!(self, Self::Triangles { solid: true, .. })
    }
    fn bytes(&self) -> u64 {
        match self {
            Self::Triangles { vertices, indices, .. } => vertices.size() + indices.size(),
            Self::Wide { segments, vertices, indices, .. } => segments.size() + vertices.size() + indices.size(),
        }
    }
}

/// One line segment (or one point: `a == b`), as the `vs_wide` shader reads it.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Segment {
    a: [f32; 3],
    b: [f32; 3],
    color_a: [f32; 4],
    color_b: [f32; 4],
}

#[derive(Debug, Clone, Copy)]
struct DrawItem {
    mesh: usize,
    /// Byte offset of this draw's batch in `draw_buffer`, and its place in the batch.
    offset: u32,
    first: u32,
    /// Index into `Renderer::materials` (its texture bind group).
    material: usize,
    /// Index into `Renderer::lods`: the LOD levels this draw belongs to.
    lod: usize,
    /// Index into `Renderer::guards`: the animated Switches it sits under.
    guard: usize,
    /// The `Scene::draws` entry this came from (for animation updates).
    source: usize,
    texture_bits: u32,
    texture_alpha: bool,
    light_mask: u32,
    /// Bit i: ClipPlane i cuts this draw.
    clip_mask: u32,
    /// Bit i: TextureProjector i reaches this draw.
    projector_mask: u32,
    /// The GeneratedCubeMapTexture this draw reflects (left out of that cube's own pictures).
    generated: Option<u32>,
    /// Its X3D layer (0 outside a LayerSet).
    layer: u32,
    transparent: bool,
    /// X3D `Shape.castShadow`.
    cast_shadow: bool,
    center: Vec3,
    /// Bounding-sphere radius (world), for frustum culling.
    radius: f32,
    /// Position in `Renderer::draws` (and in the GPU-culling buffers).
    index: usize,
    /// World matrix (ComposedShaders need it every frame).
    model: glam::Mat4,
    /// A ComposedShader: (program, slot in its uniform buffer).
    custom: Option<(usize, u32)>,
    /// Its own vertex inputs (vertex buffer 1): an index into `Renderer::attribute_buffers`.
    attributes: Option<usize>,
}

/// Every distinct pipeline we might need.
/// 🦀 `#[derive(Hash, Eq)]` is all it takes to use a struct as a map key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey {
    topology: Topology,
    blend: bool,
    cull: bool,
    wireframe: bool,
    /// A ComposedShader program (index into `Renderer::programs`) instead
    /// of the built-in shader.
    program: Option<usize>,
    /// Drawing into the float HDR target instead of the output format.
    hdr: bool,
    /// What the pass draws into.
    target: PassTarget,
    /// The mesh has a second vertex stream ([`x3d_scene::scene::ExtraVertex`]): drawn with `vs_extra`.
    extra: bool,
}

/// A draw and the pipeline it is drawn with.
type Keyed = (DrawItem, PipelineKey);

/// A RenderedTexture the renderer draws (see `rendered.rs`).
#[derive(Debug, Clone)]
struct RenderedJob {
    id: u32,
    update: x3d_scene::CubeUpdate,
    viewpoint: x3d_scene::Viewpoint,
    /// `Renderer::draws` indices left out of its picture, sorted.
    leave_out: Vec<usize>,
}

/// The kinds of pass a scene pipeline draws in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
enum PassTarget {
    /// The frame (its colour format, or HDR; MSAA as set).
    #[default]
    Main,
    /// A GeneratedCubeMapTexture face: RGBA8, one sample, mirrored (front faces clockwise).
    Cube,
    /// A RenderedTexture: RGBA8, one sample.
    Texture,
    /// Weighted-blended OIT: the accumulation and revealage targets (see `oit.rs`).
    Oit,
}

#[derive(Debug)]
struct Targets {
    size: (u32, u32),
    depth: wgpu::TextureView,
    /// The multisampled colour buffer (resolved into the real target).
    msaa: Option<wgpu::TextureView>,
}

#[derive(Debug)]
pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    color_format: wgpu::TextureFormat,
    sample_count: u32,
    supports_wireframe: bool,

    shader: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    pipelines: HashMap<PipelineKey, wgpu::RenderPipeline>,

    frame_buffer: wgpu::Buffer,
    frame_bind_group: wgpu::BindGroup,
    shadow: ShadowMaps,
    frame_layout: wgpu::BindGroupLayout,
    /// The EnvironmentLight's prefiltered cube (a black 1×1 cube when none).
    env_view: wgpu::TextureView,
    env_sampler: wgpu::Sampler,
    env: Option<crate::environment::Prepared>,
    /// Fog as the shader reads it: [type, range, 0, 0] and its colour.
    fog: ([f32; 4], [f32; 4]),
    /// The scene's LocalFogs as the frame holds them.
    local_fogs: [[f32; 4]; 2 * crate::uniforms::MAX_LOCAL_FOGS],
    /// The scene's world bounds: what the sun's shadow map has to cover.
    bounds: Aabb,
    /// What this GPU can afford (from `Gpu::budget`).
    budget: Budget,
    /// Compiled pipelines kept on disk between runs (if the GPU supports it).
    cache: Option<(wgpu::PipelineCache, std::path::PathBuf)>,
    timer: Option<GpuTimer>,
    gpu_cull: Option<GpuCull>,
    /// Hi-Z occlusion culling (`Cull::Occlusion`), made the first time it is asked for per scene.
    occlusion: Option<crate::occlusion::Occlusion>,
    /// Each draw's index count, as the GPU-culling buffers hold it.
    cull_counts: Vec<[u32; 2]>,
    /// The device takes `first_instance` in indirect arguments (batch members can be GPU-culled).
    indirect_first_instance: bool,
    /// Clustered lighting for the lights past the 16 in the frame uniform (needs compute).
    clusters: Option<crate::cluster::Clusters>,
    /// TextureProjectors and their pictures.
    projectors: crate::projectors::Projectors,
    /// Live GeneratedCubeMapTextures: the passes (made when a scene first has one) and, per cube,
    /// its `update` and the draws that reflect it.
    reflect: Option<crate::reflect::Reflect>,
    generated: Vec<(u32, x3d_scene::CubeUpdate, Vec<usize>)>,
    /// RenderedTextures some draw shows (see `rendered.rs`).
    rendered: Vec<RenderedJob>,
    /// Weighted-blended OIT targets (`RenderSettings::oit`), made when first needed.
    oit: Option<crate::oit::Oit>,
    warned_oit: bool,
    particles: Option<Particles>,
    splats: Option<Splats>,
    volumes: Volumes,
    points: Option<Points>,
    /// Spatial Glass panels over the scene (HDR path only).
    glass: Option<Glass>,
    gauss: Option<Gauss>,
    /// Did the last frame cull on the GPU? (`gpu_visible` is meaningless otherwise.)
    culled_on_gpu: bool,
    warned_budget: bool,
    draw_layout: wgpu::BindGroupLayout,
    draw_buffer: wgpu::Buffer,
    draw_bind_group: wgpu::BindGroup,
    /// Bytes between consecutive `DrawUniform`s (≥ 192, rounded up to the
    /// device's `min_uniform_buffer_offset_alignment`, usually 256).
    draw_stride: u32,
    /// Bytes of `draw_buffer` in use.
    draw_bytes: u64,

    meshes: Vec<GpuMesh>,
    /// The GPU mesh of each scene mesh (by `Arc` identity), so a morphed mesh can be rewritten in place.
    mesh_index_of: HashMap<usize, usize>,
    /// Morph generations last uploaded.
    morph_seen: Vec<u64>,
    draws: Vec<DrawItem>,
    textures: TextureCache,
    materials: Vec<Arc<MaterialTextures>>,
    /// Distinct LOD tag lists; index 0 is "not inside any LOD".
    lods: Vec<Arc<[LodTag]>>,
    /// Distinct Switch guard lists; index 0 is "under no animated Switch".
    guards: Vec<Arc<[SwitchGuard]>>,
    /// Current `whichChoice` of each animated Switch.
    switches: Vec<i32>,
    /// Compiled ComposedShaders, and which (shader, sprites) each one is.
    programs: Vec<Program>,
    program_of: HashMap<(u32, bool), Option<usize>>,
    /// Vertex buffer 1 of ComposedShader draws whose shaders read their own inputs, per (mesh, program).
    attribute_buffers: Vec<wgpu::Buffer>,
    attribute_of: HashMap<(usize, usize), usize>,
    shader_sources: Vec<ShaderSource>,
    shader_fields: Vec<Value>,
    lights: Vec<Light>,
    /// `lights[k]` is `scene.lights[light_order[k]]`: see [`light_order`].
    light_order: Vec<usize>,
    /// Bloom + tone mapping, created the first time HDR is switched on.
    post: Option<Post>,
    /// TAA and GTAO (HDR path, needs compute).
    temporal: Option<crate::temporal::Temporal>,
    background: Background,
    /// The sky pass, when the Background is more than one colour.
    sky: Option<crate::sky::Sky>,
    scene_headlight: bool,
    /// The scene's ClipPlanes in world space (see [`FrameUniform::clip_planes`]).
    clip_world: [[f32; 4]; crate::uniforms::MAX_CLIP_PLANES],
    /// X3D layers (empty without a LayerSet) and which are drawn, back to front.
    layers: Vec<x3d_scene::layering::Layer>,
    layer_order: Vec<u32>,
    targets: Option<Targets>,
    warned_lights: bool,
}

impl Renderer {
    /// `color_format`: the format of the textures you will render into.
    /// `sample_count`: 1 (no MSAA) or 4 (smooth edges).
    pub fn new(gpu: &Gpu, color_format: wgpu::TextureFormat, sample_count: u32) -> Self {
        let device = gpu.device.clone(); // 🦀 wgpu handles are cheap, reference-counted clones
        let sample_count = supported_samples(gpu, color_format, sample_count);

        // Clustered lighting needs compute and storage buffers in the fragment stage: the same
        // budget as GPU culling. Without it the shader is compiled without its `#cluster` blocks.
        let clustered = gpu.budget.gpu_cull;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene.wgsl (built in)"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(crate::cluster::scene_source(BUILTIN_SHADER, clustered))),
        });

        let uniform_entry = |dynamic: bool, size: usize| wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: wgpu::BufferSize::new(size as u64),
            },
            count: None,
        };
        let storage_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mut frame_entries = vec![
            uniform_entry(false, size_of::<FrameUniform>()),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::Cube,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ];
        frame_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 8,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        });
        if clustered {
            frame_entries.extend([storage_entry(6), storage_entry(7)]);
        }
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame layout"),
            entries: &frame_entries,
        });
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("draw layout"),
            entries: &[uniform_entry(true, BATCH * size_of::<DrawUniform>())],
        });
        let textures = TextureCache::new(&device, &gpu.queue);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene pipeline layout"),
            bind_group_layouts: &[Some(&frame_layout), Some(&draw_layout), Some(textures.layout())],
            immediate_size: 0,
        });

        let frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame uniform"),
            size: size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow = ShadowMaps::new(&device, &gpu.queue, &gpu.budget, &frame_buffer, &draw_layout);
        let env_view = upload_env_cube(&device, &gpu.queue, &[std::array::from_fn(|_| vec![[0u16; 4]])], 1);
        let env_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("environment"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let clusters = clustered.then(|| crate::cluster::Clusters::new(&device));
        let projectors = crate::projectors::Projectors::new(&device, &gpu.queue);
        let frame_bind_group = frame_group(
            &device,
            &frame_layout,
            &frame_buffer,
            &shadow,
            (&env_view, &env_sampler),
            &projectors.view,
            clusters.as_ref(),
        );

        let align = device.limits().min_uniform_buffer_offset_alignment;
        let draw_stride = (size_of::<DrawUniform>() as u32).next_multiple_of(align);
        let (draw_buffer, draw_bind_group) = Self::draw_buffer(&device, &draw_layout, 1);

        let budget = gpu.budget.clone();
        let cache = if budget.pipeline_cache {
            crate::pipeline_cache::open(&device, &gpu.adapter.get_info()).map(|(c, f, _)| (c, f))
        } else {
            None
        };
        let timer = budget.timestamps.then(|| GpuTimer::new(&device, &gpu.queue));
        let gpu_cull = budget.gpu_cull.then(|| GpuCull::new(&device, cache.as_ref().map(|c| &c.0)));
        let budget_particles = budget.gpu_cull; // same need: compute
        Self {
            queue: gpu.queue.clone(),
            color_format,
            sample_count,
            supports_wireframe: gpu.supports_wireframe(),
            shader,
            pipeline_layout,
            pipelines: HashMap::new(),
            frame_buffer,
            frame_bind_group,
            shadow,
            frame_layout,
            env_view,
            env_sampler,
            env: None,
            fog: ([0.0; 4], [0.0; 4]),
            local_fogs: [[0.0; 4]; 2 * crate::uniforms::MAX_LOCAL_FOGS],
            bounds: Aabb::EMPTY,
            budget,
            cache,
            timer,
            particles: if budget_particles { Particles::new(&device) } else { None },
            splats: if budget_particles { Splats::new(&device) } else { None },
            volumes: Volumes::new(&device),
            points: if budget_particles { Points::new(&device) } else { None },
            glass: None,
            gauss: if budget_particles { Gauss::new(&device) } else { None },
            gpu_cull,
            occlusion: None,
            cull_counts: Vec::new(),
            indirect_first_instance: gpu.device.features().contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
            clusters,
            projectors,
            reflect: None,
            generated: Vec::new(),
            rendered: Vec::new(),
            oit: None,
            warned_oit: false,
            culled_on_gpu: false,
            warned_budget: false,
            draw_layout,
            draw_buffer,
            draw_bind_group,
            draw_stride,
            draw_bytes: 0,
            meshes: Vec::new(),
            mesh_index_of: HashMap::new(),
            morph_seen: Vec::new(),
            draws: Vec::new(),
            textures,
            materials: Vec::new(),
            lods: Vec::new(),
            guards: Vec::new(),
            switches: Vec::new(),
            programs: Vec::new(),
            program_of: HashMap::new(),
            attribute_buffers: Vec::new(),
            attribute_of: HashMap::new(),
            shader_sources: Vec::new(),
            shader_fields: Vec::new(),
            lights: Vec::new(),
            light_order: Vec::new(),
            background: Background::default(),
            sky: None,
            scene_headlight: true,
            clip_world: [[0.0; 4]; crate::uniforms::MAX_CLIP_PLANES],
            layers: Vec::new(),
            layer_order: Vec::new(),
            targets: None,
            post: None,
            temporal: None,
            warned_lights: false,
            device,
        }
    }

    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }
    pub fn supports_wireframe(&self) -> bool {
        self.supports_wireframe
    }
    pub fn color_format(&self) -> wgpu::TextureFormat {
        self.color_format
    }

    fn draw_buffer(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        bytes: u64,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let window = (BATCH * size_of::<DrawUniform>()) as u64;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("draw uniforms"),
            size: bytes + window, // the window must fit after the last batch's offset
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("draw bind group"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                // Bind a *window* of one batch; the dynamic offset slides it.
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(window),
                }),
            }],
        });
        (buffer, bind_group)
    }

    /// Upload a scene: vertex/index buffers for each unique mesh, and one
    /// big uniform buffer holding every draw's matrices and material.
    pub fn set_scene(&mut self, scene: &Scene) {
        self.light_order = light_order(&scene.lights, MAX_LIGHTS);
        if let Some(t) = &mut self.temporal {
            t.reset();
        }
        // Before the environment: that rebuilds the frame bind group, which holds the pictures.
        self.projectors.set_scene(&self.device, &self.queue, scene);
        self.set_environment(scene);
        self.meshes.clear();
        self.draws.clear();
        self.materials.clear();
        self.lods = vec![Arc::from([])];
        self.guards = vec![Arc::from([])];
        self.programs.clear();
        self.program_of.clear();
        self.attribute_buffers.clear();
        self.attribute_of.clear();
        self.shader_sources.clone_from(&scene.shaders);
        self.shader_fields.clone_from(&scene.shader_fields);
        self.bounds = scene.bounds();
        self.layers.clone_from(&scene.layers);
        self.layer_order = scene.drawn_layers();
        if self.layers.len() > crate::uniforms::MAX_LAYERS {
            log::warn!("{} layers: only the first {} are drawn", self.layers.len(), crate::uniforms::MAX_LAYERS);
        }
        let mut slots: Vec<u32> = Vec::new();
        self.textures.set_background(&scene.background);
        self.textures.set_rendered(&scene.rendered_textures);
        if scene.clip_planes.len() > crate::uniforms::MAX_CLIP_PLANES {
            log::warn!(
                "{} ClipPlanes: the first {} cut, the rest are left out",
                scene.clip_planes.len(),
                crate::uniforms::MAX_CLIP_PLANES
            );
        }
        self.set_clip_planes(scene);
        let mut material_of: HashMap<*const MaterialTextures, usize> = HashMap::new();

        // 🦀 `Arc::as_ptr` gives a stable identity for shared meshes, so a
        // DEF'd mesh USE'd 100 times is uploaded once.
        let mut index_of: HashMap<*const Mesh, usize> = HashMap::new();
        let mut twin_of: HashMap<u64, Vec<(Arc<Mesh>, usize)>> = HashMap::new();
        // Large PointSets go to the GPU point-cloud path instead.
        let clouds: std::collections::HashSet<usize> = match &mut self.points {
            Some(p) => p.set_scene(&self.device, &self.queue, scene).into_iter().collect(),
            None => Default::default(),
        };

        for (source, draw) in scene.draws.iter().enumerate() {
            let mesh = &draw.mesh;
            if mesh.indices.is_empty() || clouds.contains(&source) {
                continue;
            }
            let mesh_index = *index_of.entry(Arc::as_ptr(mesh)).or_insert_with(|| {
                // Two meshes with the same bytes (written out twice in the file) are one mesh too, unless one of
                // them morphs: then it needs a buffer of its own.
                let morphs = scene.morphs.iter().any(|m| Arc::ptr_eq(&m.mesh, mesh));
                let twins = twin_of.entry(mesh_hash(mesh)).or_default();
                if let Some(&(_, i)) = twins.iter().find(|(m, _)| !morphs && same_mesh(m, mesh)) {
                    return i;
                }
                self.meshes.push(upload(&self.device, mesh));
                twins.push((Arc::clone(mesh), self.meshes.len() - 1));
                self.meshes.len() - 1
            });
            // Textures are cached across scenes, so a hot reload doesn't
            // decode every image again.
            let textures = self.textures.material(&draw.material.textures);
            let (texture_bits, texture_alpha) = (textures.bits, textures.has_alpha);
            let material = *material_of.entry(Arc::as_ptr(&textures)).or_insert_with(|| {
                self.materials.push(textures);
                self.materials.len() - 1
            });
            // 🦀 `fold` builds the bit mask: bit i = scene light i reaches this draw.
            let light_mask =
                self.light_order.iter().map(|&i| &scene.lights[i]).take(32).enumerate().fold(0u32, |mask, (i, l)| {
                    // A light lights its own layer only.
                    if l.layer == draw.layer && l.reaches(&draw.scopes) { mask | 1 << i } else { mask }
                });
            let clip_mask = draw
                .clips
                .iter()
                .filter(|&&c| (c as usize) < crate::uniforms::MAX_CLIP_PLANES)
                .fold(0u32, |mask, &c| mask | 1 << c);
            let projector_mask = self.projectors.mask(draw.layer, &draw.scopes);
            let generated = match &draw.material.textures.reflection {
                Some(x3d_scene::Reflection::Generated(g)) => Some(g.id),
                _ => None,
            };
            // A ComposedShader? Compile it once per (shader, sprites).
            let custom = draw.material.shader.and_then(|id| {
                let sprites = mesh.topology == Topology::Points;
                let program = (*self.program_of.entry((id, sprites)).or_insert_with(|| {
                    let src = &scene.shaders[id as usize];
                    let built =
                        custom::compile(src, sprites).and_then(|c| Program::new(&self.device, c, src.label.clone(), 1));
                    match built {
                        Ok(p) => {
                            self.programs.push(p);
                            slots.push(0);
                            Some(self.programs.len() - 1)
                        }
                        Err(e) => {
                            log::warn!("{} falls back to the built-in shading:\n{e}", src.label);
                            None
                        }
                    }
                }))?;
                slots[program] += 1;
                Some((program, slots[program] - 1))
            });
            // FloatVertexAttribute & co.: packed for this program's inputs, once per (mesh, program).
            let attributes = custom.and_then(|(program, _)| {
                let wanted = &self.programs[program].attributes;
                if wanted.is_empty() {
                    return None;
                }
                Some(*self.attribute_of.entry((mesh_index, program)).or_insert_with(|| {
                    let data = custom::attribute_data(wanted, mesh);
                    self.attribute_buffers.push(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("ComposedShader attributes"),
                        contents: bytemuck::cast_slice(&data),
                        usage: wgpu::BufferUsages::VERTEX,
                    }));
                    self.attribute_buffers.len() - 1
                }))
            });
            let lod = intern_lod(&mut self.lods, &draw.lod);
            let guard = intern_guard(&mut self.guards, &draw.switches);
            self.draws.push(DrawItem {
                mesh: mesh_index,
                offset: 0,
                first: 0,
                material,
                lod,
                guard,
                source,
                texture_bits,
                texture_alpha,
                light_mask,
                clip_mask,
                projector_mask,
                generated,
                layer: draw.layer,
                transparent: false,
                cast_shadow: draw.cast_shadow,
                center: Vec3::ZERO,
                radius: 0.0,
                index: self.draws.len(),
                model: draw.transform,
                custom,
                attributes,
            });
        }
        if let Some(p) = &mut self.particles {
            p.set_scene(&self.device, &self.queue, scene);
        }
        if let Some(s) = &mut self.splats {
            s.set_scene(&self.device, &self.queue, scene);
        }
        self.volumes.set_scene(&self.device, &self.queue, scene);
        if let Some(g) = &mut self.gauss {
            g.set_scene(&self.device, &self.queue, scene);
        }
        self.assign_batches();
        self.generated.clear();
        for (i, d) in self.draws.iter().enumerate() {
            let Some(id) = d.generated else { continue };
            match self.generated.iter_mut().find(|g| g.0 == id) {
                Some(g) => g.2.push(i),
                None => {
                    let update = match &scene.draws[d.source].material.textures.reflection {
                        Some(x3d_scene::Reflection::Generated(g)) => g.update,
                        _ => x3d_scene::CubeUpdate::None,
                    };
                    self.generated.push((id, update, vec![i]));
                }
            }
        }
        let mut ids: Vec<u32> = self.generated.iter().map(|g| g.0).collect();
        self.textures.keep_generated(&ids);
        self.rendered = scene
            .rendered_textures
            .iter()
            .filter(|r| self.textures.rendered_mut(r.id).is_some())
            .take(crate::reflect::MAX_RENDERED)
            .map(|r| {
                // Left out: the draws that show it, and its excludeNodes.
                let mut leave_out: Vec<usize> = self
                    .draws
                    .iter()
                    .filter(|d| {
                        let m = &scene.draws[d.source].material.textures;
                        r.exclude.contains(&(d.source as u32))
                            || m.slots().into_iter().flatten().any(|t| t.rendered_id() == Some(r.id))
                    })
                    .map(|d| d.index)
                    .collect();
                leave_out.sort_unstable();
                RenderedJob { id: r.id, update: r.update, viewpoint: r.viewpoint.clone(), leave_out }
            })
            .collect();
        if scene.rendered_textures.len() > crate::reflect::MAX_RENDERED {
            log::warn!(
                "{} RenderedTextures: the first {} shown are drawn",
                scene.rendered_textures.len(),
                crate::reflect::MAX_RENDERED
            );
        }
        ids.extend(self.rendered.iter().map(|r| r.id));
        if let Some(r) = &mut self.reflect {
            r.keep(&ids);
        }
        if !ids.is_empty() && self.reflect.is_none() {
            self.reflect = Some(crate::reflect::Reflect::new(&self.device, &self.queue));
        }
        if self.generated.len() > crate::reflect::MAX_PER_FRAME {
            log::warn!(
                "{} GeneratedCubeMapTextures: the first {} are drawn, the rest keep the Background",
                self.generated.len(),
                crate::reflect::MAX_PER_FRAME
            );
        }
        self.mesh_index_of = index_of.iter().map(|(&k, &v)| (k as usize, v)).collect();
        // a scene loaded mid-animation (x3d-view render --time) already has morphed points: upload them now
        self.morph_seen = vec![u64::MAX; scene.morphs.len()];
        self.upload_morphs(scene);
        if self.draw_bytes + (BATCH * size_of::<DrawUniform>()) as u64 > self.draw_buffer.size() {
            (self.draw_buffer, self.draw_bind_group) =
                Self::draw_buffer(&self.device, &self.draw_layout, self.draw_bytes);
        }
        if let Some(gc) = &mut self.gpu_cull {
            // With INDIRECT_FIRST_INSTANCE a batch member's place in its batch goes in the arguments too,
            // so the GPU can skip it like any other draw.
            let first_instance = self.indirect_first_instance;
            let counts: Vec<[u32; 2]> = self
                .draws
                .iter()
                .map(|d| match &self.meshes[d.mesh] {
                    GpuMesh::Triangles { index_count, .. } => {
                        [*index_count, if first_instance && d.custom.is_none() { d.first } else { 0 }]
                    }
                    GpuMesh::Wide { .. } => [0, 0],
                })
                .collect();
            gc.set_scene(&self.device, &counts);
            self.cull_counts = counts;
            self.occlusion = None;
        }
        self.write_draw_uniforms(scene);
        for (program, n) in self.programs.iter_mut().zip(&slots) {
            program.reserve(&self.device, *n as usize);
        }

        self.lights = self.light_order.iter().map(|&i| scene.lights[i]).collect();
        self.switches.clone_from(&scene.switches);
        self.background = scene.background.clone();
        self.sky = (!self.background.is_plain()).then(|| {
            let faces = self.background.panorama.each_ref().map(|t| {
                t.as_ref().and_then(|t| {
                    crate::environment::open(t).map_err(|e| log::warn!("Background image {e}; left out")).ok()
                })
            });
            crate::sky::Sky::new(&self.device, &self.queue, &self.background, &faces)
        });
        self.fog = scene.fog.map_or(([0.0; 4], [0.0; 4]), |f| {
            ([if f.exponential { 2.0 } else { 1.0 }, f.visibility_range, 0.0, 0.0], f.color.extend(1.0).to_array())
        });
        self.local_fogs = [[0.0; 4]; 2 * crate::uniforms::MAX_LOCAL_FOGS];
        for (i, f) in scene.local_fogs.iter().take(crate::uniforms::MAX_LOCAL_FOGS).enumerate() {
            self.local_fogs[2 * i] = [if f.exponential { 2.0 } else { 1.0 }, f.visibility_range, 0.0, 0.0];
            self.local_fogs[2 * i + 1] = f.color.extend(1.0).to_array();
        }
        if scene.local_fogs.len() > crate::uniforms::MAX_LOCAL_FOGS {
            log::warn!(
                "{} LocalFogs: the first {} are drawn, shapes in the others keep the scene's Fog",
                scene.local_fogs.len(),
                crate::uniforms::MAX_LOCAL_FOGS
            );
        }
        self.scene_headlight = scene.headlight;
        log::info!(
            "uploaded {} meshes, {} draws, {} materials ({} KiB of vertices, {} KiB of textures)",
            self.meshes.len(),
            self.draws.len(),
            self.materials.len(),
            self.meshes.iter().map(GpuMesh::bytes).sum::<u64>() / 1024,
            self.textures.bytes() / 1024
        );
    }

    /// Follow an animated scene: call after [`Scene::advance`] with what it
    /// changed. Cheap when nothing did.
    pub fn update(&mut self, scene: &Scene, changes: &Changes) {
        // A Script added children: new draws, so everything is uploaded again (textures stay cached).
        if changes.scene {
            self.set_scene(scene);
        }
        if changes.transforms || changes.materials {
            self.write_draw_uniforms(scene);
        }
        if changes.transforms {
            self.set_clip_planes(scene);
            self.projectors.set_worlds(scene);
        }
        if changes.lights {
            if self.light_order.len() != scene.lights.len() {
                self.light_order = light_order(&scene.lights, MAX_LIGHTS);
            }
            self.lights = self.light_order.iter().map(|&i| scene.lights[i]).collect();
        }
        if changes.switches {
            self.switches.clone_from(&scene.switches);
        }
        if changes.shader_fields {
            self.shader_fields.clone_from(&scene.shader_fields);
        }
        if changes.morphs {
            self.upload_morphs(scene);
        }
    }

    /// Rewrite the vertex buffer of every mesh whose Coordinate took new points since the last upload.
    /// Same faces, same vertex count: the buffer is written in place, nothing is re-batched.
    fn upload_morphs(&mut self, scene: &Scene) {
        self.morph_seen.resize(scene.morphs.len(), 0);
        for (seen, m) in self.morph_seen.iter_mut().zip(&scene.morphs) {
            if *seen == m.generation {
                continue;
            }
            *seen = m.generation;
            let Some(&i) = self.mesh_index_of.get(&(Arc::as_ptr(&m.mesh) as usize)) else { continue };
            if let Some(GpuMesh::Triangles { vertices, .. }) = self.meshes.get(i) {
                let bytes: &[u8] = bytemuck::cast_slice(&m.vertices);
                if bytes.len() as u64 == vertices.size() {
                    self.queue.write_buffer(vertices, 0, bytes);
                }
            }
        }
    }

    /// Draws of one mesh with the same textures, LOD level and Switch sit side by side in a batch, so
    /// they can go out as one instanced draw call whatever their matrices and colours.
    fn assign_batches(&mut self) {
        let mut groups: HashMap<(usize, usize, usize, usize), Vec<usize>> = HashMap::new();
        let mut order: Vec<Vec<usize>> = Vec::new();
        let mut keys: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (i, d) in self.draws.iter().enumerate() {
            if d.custom.is_some() || self.meshes[d.mesh].topology() != Topology::Triangles {
                order.push(vec![i]);
                continue;
            }
            let key = (d.mesh, d.material, d.lod, d.guard);
            groups.entry(key).or_insert_with(|| {
                keys.push(key);
                Vec::new()
            });
            groups.get_mut(&key).expect("just inserted").push(i);
        }
        order.extend(keys.iter().flat_map(|k| groups[k].chunks(BATCH).map(<[usize]>::to_vec)));
        let align = self.device.limits().min_uniform_buffer_offset_alignment;
        let mut at = 0u32;
        for batch in order {
            for (first, &i) in batch.iter().enumerate() {
                (self.draws[i].offset, self.draws[i].first) = (at, first as u32);
            }
            at += (batch.len() as u32 * size_of::<DrawUniform>() as u32).next_multiple_of(align).max(self.draw_stride);
        }
        self.draw_bytes = u64::from(at);
    }

    /// Place the scene's ClipPlanes in the world (they move with their Transforms). A disabled one cuts nothing.
    fn set_clip_planes(&mut self, scene: &Scene) {
        self.clip_world = [[0.0, 0.0, 0.0, 1.0]; crate::uniforms::MAX_CLIP_PLANES];
        for (slot, c) in self.clip_world.iter_mut().zip(&scene.clip_planes) {
            if c.enabled {
                let m = scene.nodes.get(c.node as usize).map_or(glam::Mat4::IDENTITY, |n| n.world);
                *slot = c.world(m).to_array();
            }
        }
    }

    /// (Re)write every draw's matrices and material into the uniform buffer.
    fn write_draw_uniforms(&mut self, scene: &Scene) {
        let mut bytes = vec![0u8; (self.draw_bytes as usize).max(16)];
        for item in &mut self.draws {
            let at = item.offset as usize + item.first as usize * size_of::<DrawUniform>();
            let draw: &Draw = &scene.draws[item.source];
            let uniform = DrawUniform::new(
                draw.transform,
                &draw.material,
                draw.mesh.has_colors,
                item.texture_bits,
                item.light_mask,
            );
            let mut uniform = uniform;
            uniform.line[1] = (draw.label + 1) as f32; // the ObjectId view's colour (exact below 2^24)
            uniform.light_mask[1] = item.clip_mask;
            uniform.light_mask[2] = item.layer;
            // Projector bits; the FillProperties bits above them come from the material.
            uniform.light_mask[3] = (uniform.light_mask[3] & !crate::uniforms::draw_bits::PROJECTORS)
                | (item.projector_mask & crate::uniforms::draw_bits::PROJECTORS);
            uniform.khr[3] =
                draw.fog.filter(|&f| (f as usize) < crate::uniforms::MAX_LOCAL_FOGS).map_or(0.0, |f| (f + 1) as f32);
            // FogCoordinate depths ride in texcoord r, which a 3D texture's bounding-box coordinates replace.
            if draw.mesh.fog_coords && draw.material.textures.volume.is_none() {
                uniform.flags[1] |= 2;
            }
            if let Some(g) = draw.mesh.texgen {
                crate::uniforms::set_texgen(&mut uniform, &g, draw.material.pbr.is_some());
            }
            crate::uniforms::set_texcoord_sets(&mut uniform, &draw.mesh);
            bytes[at..at + size_of::<DrawUniform>()].copy_from_slice(bytemuck::bytes_of(&uniform));
            // X_ITE's rule: blended if the material is transparent, the base
            // texture has alpha, or the colours come from a ColorRGBA node.
            item.transparent = draw.material.blends(item.texture_alpha || draw.mesh.rgba_colors);
            let bounds = draw.world_bounds();
            item.center = bounds.center();
            item.radius = if bounds.is_empty() { 0.0 } else { bounds.size().length() * 0.5 };
            // Other layers have cameras of their own: never culled by this one's frustum.
            if item.layer != 0 {
                item.radius = 1e18;
            }
            item.model = draw.transform;
        }
        self.queue.write_buffer(&self.draw_buffer, 0, &bytes);
        if let Some(spheres) = self.gpu_cull.as_ref().and_then(|g| g.spheres.as_ref()) {
            let data: Vec<[f32; 4]> = self.draws.iter().map(|d| d.center.extend(d.radius).to_array()).collect();
            self.queue.write_buffer(spheres, 0, bytemuck::cast_slice(&data));
        }
    }

    /// Replace the shader. On any compile/validation error the old shader
    /// keeps running and the error text comes back as `Err`.
    pub fn reload_shader(&mut self, source: &str) -> Result<(), String> {
        // 🎨 Error scopes catch validation errors instead of sending them to
        // the global handler, so we can decide what to do with them.
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene.wgsl (reloaded)"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(crate::cluster::scene_source(source, self.clusters.is_some()))),
        });
        // Build one pipeline too: that catches entry points or bindings that
        // no longer match the Rust side.
        let key = PipelineKey {
            topology: Topology::Triangles,
            blend: false,
            cull: true,
            wireframe: false,
            program: None,
            hdr: false,
            target: PassTarget::Main,
            extra: false,
        };
        let probe = self.create_pipeline(&module, key);
        if let Some(err) = crate::gpu::scope_error(scope.pop()) {
            return Err(err.to_string());
        }
        self.shader = module;
        self.shadow.pipeline = None;
        self.pipelines.clear();
        self.pipelines.insert(key, probe);
        Ok(())
    }

    fn create_pipeline(&self, shader: &wgpu::ShaderModule, key: PipelineKey) -> wgpu::RenderPipeline {
        // Triangles read one Vertex per vertex; lines and points read one
        // Segment per *instance* and build a quad from it (see `vs_wide`).
        let wide = key.topology != Topology::Triangles;
        let vertex_layout = if wide {
            wgpu::VertexBufferLayout {
                array_stride: size_of::<Segment>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![
                    0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x4
                ],
            }
        } else {
            wgpu::VertexBufferLayout {
                array_stride: size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                // position, normal, colour, texcoord → @location(0) … (3) in the shader.
                attributes: &wgpu::vertex_attr_array![
                    0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x3
                ],
            }
        };
        let topology = wgpu::PrimitiveTopology::TriangleList;
        // Tangents and texture coordinate sets 2–4 → @location(4) … (7).
        let extra_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<x3d_scene::scene::ExtraVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![4 => Float32x4, 5 => Float32x3, 6 => Float32x3, 7 => Float32x3],
        };
        let extra = key.extra && !wide;
        let buffers = if extra { vec![Some(vertex_layout), Some(extra_layout)] } else { vec![Some(vertex_layout)] };
        self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&format!("{key:?}")),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(if wide {
                    "vs_wide"
                } else if extra {
                    "vs_extra"
                } else {
                    "vs_main"
                }),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState {
                topology,
                // X3D's ccw='true'; a cube face is drawn mirrored, which turns the winding round.
                front_face: if key.target == PassTarget::Cube { wgpu::FrontFace::Cw } else { wgpu::FrontFace::Ccw },
                cull_mode: key.cull.then_some(wgpu::Face::Back),
                polygon_mode: if key.wireframe { wgpu::PolygonMode::Line } else { wgpu::PolygonMode::Fill },
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                // Transparent surfaces test depth but don't write it, so
                // things behind them still draw.
                depth_write_enabled: Some(!key.blend),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: if matches!(key.target, PassTarget::Cube | PassTarget::Texture) { 1 } else { self.sample_count },
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(if key.target == PassTarget::Oit { "fs_oit" } else { "fs_main" }),
                compilation_options: Default::default(),
                targets: &match key.target {
                    PassTarget::Main => vec![Some(wgpu::ColorTargetState {
                        format: if key.hdr { HDR_FORMAT } else { self.color_format },
                        blend: key.blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    PassTarget::Cube | PassTarget::Texture => vec![Some(wgpu::ColorTargetState {
                        format: crate::textures::GENERATED_FORMAT,
                        blend: key.blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    PassTarget::Oit => crate::oit::targets().to_vec(),
                },
            }),
            multiview_mask: None,
            cache: self.cache.as_ref().map(|c| &c.0),
        })
    }

    fn ensure_targets(&mut self, size: (u32, u32)) {
        if self.targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let texture = |label, format, samples| {
            self.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let depth = {
            // TAA/GTAO and the Hi-Z pyramid read depth in a compute pass, where the GPU can run them.
            let usage = if self.budget.gpu_cull {
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
            } else {
                wgpu::TextureUsages::RENDER_ATTACHMENT
            };
            self.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("depth"),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: self.sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format: DEPTH_FORMAT,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let msaa = (self.sample_count > 1).then(|| texture("msaa colour", self.color_format, self.sample_count));
        self.targets = Some(Targets { size, depth, msaa });
    }

    /// Draw one frame into `target` (a view of a `color_format` texture).
    pub fn render(
        &mut self,
        target: &wgpu::TextureView,
        size: (u32, u32),
        camera: &OrbitCamera,
        settings: &RenderSettings,
    ) -> FrameStats {
        let started = Instant::now();
        let mut stats = FrameStats::default();
        self.ensure_targets(size);
        // The budget can veto what the settings ask for (a WebGL2-class GPU
        // gets no float targets); say so once.
        let hdr = settings.hdr() && self.budget.hdr;
        let wants_gpu_cull = matches!(settings.cull, Cull::Gpu | Cull::Occlusion);
        let gpu_culling = wants_gpu_cull && self.gpu_cull.is_some();
        if ((settings.hdr() && !hdr) || (wants_gpu_cull && !gpu_culling))
            && !std::mem::replace(&mut self.warned_budget, true)
        {
            log::warn!(
                "the GPU budget turns off: {}{}(see `x3d-view adapters --budget`)",
                if settings.hdr() && !hdr { "HDR/tone map/bloom " } else { "" },
                if wants_gpu_cull && !gpu_culling { "GPU culling (using CPU culling) " } else { "" }
            );
        }
        let cpu_culling = settings.cull == Cull::Cpu || (wants_gpu_cull && !gpu_culling);
        let occluding = gpu_culling && settings.cull == Cull::Occlusion;
        self.culled_on_gpu = gpu_culling;
        if let Some(timer) = &mut self.timer {
            timer.begin_frame();
        }
        if hdr {
            let post = self.post.get_or_insert_with(|| {
                let cache = self.cache.as_ref().map(|c| &c.0);
                Post::new(&self.device, &self.queue, self.color_format, self.sample_count, cache)
            });
            post.ensure(&self.device, size);
        }
        // In HDR the scene writes display values unclipped and unencoded;
        // exposure is applied once, by the tone-mapping pass.
        let srgb_out = self.color_format.is_srgb() && !hdr;
        let temporal_on = hdr && self.budget.gpu_cull && (settings.taa || settings.ao > 0.0);
        if temporal_on {
            let samples = self.sample_count;
            if self.temporal.as_ref().is_none_or(|t| t.samples() != samples) {
                self.temporal = Some(crate::temporal::Temporal::new(&self.device, samples));
            }
        }
        let jitter = match &self.temporal {
            Some(t) if temporal_on => t.jitter(settings.taa, size),
            _ => glam::Vec2::ZERO,
        };
        let exposure = if hdr { 1.0 } else { settings.exposure };

        // --- 1. per-frame uniform ------------------------------------------
        let aspect = size.0 as f32 / size.1.max(1) as f32;
        let view = camera.view();
        let (near, far) = camera.near_far();
        let headlight = settings.headlight.unwrap_or(self.scene_headlight);
        // 🦀 Iterator chains: the headlight (if on) first, then scene lights.
        let scene_lights: Vec<Light> = headlight
            .then(|| Light::headlight(camera.forward()))
            .into_iter()
            .chain(self.lights.iter().cloned())
            .collect();
        let mut plan = if settings.shadows {
            shadows::plan(
                &scene_lights[..scene_lights.len().min(MAX_LIGHTS)],
                camera,
                aspect,
                &self.bounds,
                &self.budget,
            )
        } else {
            ShadowPlan::none()
        };
        // Projectors that stop at what they meet take shadow layers after the lights'.
        let (projectors, projector_count) = self.projectors.frame(
            &self.bounds,
            settings.shadows.then_some(&mut plan),
            if self.shadow.local_size > 0 { self.budget.local_shadow_layers } else { 0 },
        );
        let mut lights: Vec<GpuLight> = scene_lights.iter().map(GpuLight::from).collect();
        for &(i, m) in &plan.local {
            lights[i].spot[2] = m as f32;
        }
        // Past the uniform's 16: global point and spot lights go to the light clusters (if this
        // GPU has them); directional and scoped ones there have nowhere to go.
        let extra: Vec<GpuLight> = if self.clusters.is_some() && lights.len() > MAX_LIGHTS {
            scene_lights[MAX_LIGHTS..]
                .iter()
                .zip(&lights[MAX_LIGHTS..])
                .filter(|(l, _)| {
                    l.on && l.scope.is_none()
                        && l.layer == 0
                        && !matches!(l.kind, x3d_scene::LightKind::Directional { .. })
                })
                .map(|(_, g)| *g)
                .take(crate::cluster::MAX_EXTRA)
                .collect()
        } else {
            Vec::new()
        };
        let dropped = lights.len().saturating_sub(MAX_LIGHTS) - extra.len();
        if dropped > 0 && !std::mem::replace(&mut self.warned_lights, true) {
            log::warn!(
                "{} lights; {} past the first {MAX_LIGHTS} are ignored{}",
                lights.len(),
                dropped,
                if self.clusters.is_some() {
                    " (only global point and spot lights, on, fit the light clusters)"
                } else {
                    " (this GPU has no clustered lighting)"
                }
            );
        }
        let cluster_z = [near, far, (far / near.max(1e-6)).max(1.0001).ln(), 0.0];
        let proj = glam::Mat4::from_translation(jitter.extend(0.0)) * camera.projection(aspect);
        let mut frame = FrameUniform {
            view_proj: (proj * view).to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            camera_pos: camera.eye().extend(exposure).into(),
            params: [
                lights.len().min(MAX_LIGHTS) as u32,
                settings.view as u32,
                settings.color_mode as u32,
                u32::from(srgb_out)
                    | u32::from(headlight) << 1
                    | u32::from(hdr) << 2
                    | u32::from(settings.encode == Encode::Gamma22) << 3,
            ],
            near_far: [
                near,
                far,
                (camera.distance - camera.scene_radius).max(near),
                camera.distance + camera.scene_radius,
            ],
            viewport: [size.0 as f32, size.1 as f32, settings.line_scale, 0.0],
            shadow: [
                plan.sun.map_or(-1.0, |(i, _)| i as f32),
                plan.cascades as f32,
                0.0005,
                plan.sun.map_or(1.0, |(_, s)| s),
            ],
            cascade_far: plan.cascade_far,
            cascade_texel: plan.cascade_texel,
            shadow_maps: [
                1.0 / self.shadow.sun_size.max(1) as f32,
                1.0 / self.shadow.local_size.max(1) as f32,
                0.0,
                0.0,
            ],
            shadow_mats: plan.mats.map(|m| m.to_cols_array_2d()),
            env: [
                f32::from(u8::from(self.env.is_some())),
                crate::environment::mip_levels() as f32,
                settings.ibl as u32 as f32,
                0.0,
            ],
            env_color: self.env.as_ref().map_or([0.0; 4], |e| e.color_intensity.extend(1.0).to_array()),
            env_rotation: self.env.as_ref().map_or(glam::Mat4::IDENTITY, |e| e.rotation).to_cols_array_2d(),
            env_sh: self.env.as_ref().map_or([[0.0; 4]; 9], |e| e.sh.map(|c| c.extend(0.0).to_array())),
            fog: self.fog.0,
            fog_color: self.fog.1,
            lights: [bytemuck::Zeroable::zeroed(); MAX_LIGHTS],
            clusters: [crate::cluster::DIMS[0], crate::cluster::DIMS[1], crate::cluster::DIMS[2], extra.len() as u32],
            cluster_z,
            clip_planes: self.clip_world,
            layers: self.gpu_layers(camera, proj, view, aspect, jitter),
            projectors,
            projector_count: [projector_count, 0, 0, 0],
            local_fogs: self.local_fogs,
        };
        for (slot, light) in frame.lights.iter_mut().zip(&lights) {
            *slot = *light;
        }
        stats.lights = frame.params[0] + frame.clusters[3];
        self.queue.write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&frame));

        // --- 2. order the draws --------------------------------------------
        let wireframe = settings.wireframe && self.supports_wireframe;
        let eye = camera.eye();
        let key_for = |d: &DrawItem, meshes: &[GpuMesh]| {
            let m = &meshes[d.mesh];
            PipelineKey {
                topology: m.topology(),
                blend: d.transparent,
                cull: settings.cull_back_faces && m.solid(),
                wireframe: wireframe && m.topology() == Topology::Triangles && d.custom.is_none(),
                program: d.custom.map(|(p, _)| p),
                hdr,
                target: PassTarget::Main,
                extra: m.has_extra() && d.custom.is_none(),
            }
        };
        let planes = cull::frustum_planes(camera.projection(aspect) * view);
        let selected = |d: &&DrawItem| {
            let shown = match self.meshes[d.mesh].topology() {
                Topology::Triangles => true,
                Topology::Lines => settings.show_lines,
                Topology::Points => settings.show_points,
            };
            // X3D LOD: draw only the level the camera's distance picks.
            // …and only the chosen child of each animated Switch.
            let switched_on = self.guards[d.guard].iter().all(|g| self.switches[g.switch as usize] == g.child as i32);
            let drawn = self.layer_rank(d.layer).is_some();
            shown && drawn && switched_on && self.lods[d.lod].iter().all(|t| t.active(eye))
        };
        let mut culled = 0;
        let (mut transparent, mut opaque): (Vec<DrawItem>, Vec<DrawItem>) = self
            .draws
            .iter()
            .filter(selected)
            .filter(|d| {
                // 🎨 CPU frustum culling: a bounding sphere entirely outside the view.
                let keep = !cpu_culling || d.layer != 0 || cull::sphere_visible(&planes, d.center, d.radius);
                culled += u32::from(!keep);
                keep
            })
            .partition(|d| d.transparent);
        stats.culled = culled;
        // Batch members next to each other, so runs of them become one call.
        opaque.sort_by_key(|d| (d.offset, d.first));
        // Shadow casters ignore the camera's frustum: something behind you
        // can still throw a shadow in front of you. One exception: geometry
        // that *encloses* the camera and most of the scene (a sky bubble, a
        // star dome) would put everything in its shadow, so it doesn't cast.
        let scene_r = self.bounds.size().length() * 0.5;
        let encloses = |d: &DrawItem| d.center.distance(eye) < d.radius && d.radius > 0.9 * scene_r;
        let casters: Vec<(u32, u32, usize)> = if plan.passes.is_empty() {
            Vec::new()
        } else {
            let mut c: Vec<(u32, u32, usize)> = self
                .draws
                .iter()
                .filter(selected)
                .filter(|d| d.cast_shadow && !d.transparent && d.layer == 0 && !encloses(d))
                .map(|d| (d.offset, d.first, d.mesh))
                .collect();
            c.sort_unstable();
            c
        };
        // Back to front: farthest first. `total_cmp` sorts floats without
        // panicking on NaN (f32 is only `PartialOrd`).
        // Layer by layer, back to front (another layer's eye is its own camera's).
        let eye_of = |d: &DrawItem| match self.layers.get(d.layer as usize).and_then(x3d_scene::layering::Layer::eye) {
            Some(e) if d.layer != 0 => e,
            _ => eye,
        };
        transparent.sort_by(|a, b| {
            self.layer_rank(a.layer)
                .cmp(&self.layer_rank(b.layer))
                .then_with(|| b.center.distance_squared(eye_of(b)).total_cmp(&a.center.distance_squared(eye_of(a))))
        });
        let ordered: Vec<(DrawItem, PipelineKey)> =
            opaque.into_iter().chain(transparent).map(|d| (d, key_for(&d, &self.meshes))).collect();

        // Weighted-blended OIT: the built-in transparent draws go to the accumulation pass instead.
        let oit_on = settings.oit
            && self.budget.hdr
            && !settings.view.is_data()
            && ordered.iter().any(|(d, k)| d.transparent && k.program.is_none());
        if settings.oit && !self.budget.hdr && !std::mem::replace(&mut self.warned_oit, true) {
            log::warn!("order-independent transparency needs float render targets: sorted blending instead");
        }
        let (ordered, oit_items): (Vec<Keyed>, Vec<Keyed>) = if oit_on {
            ordered.into_iter().partition(|(d, k)| !(d.transparent && k.program.is_none()))
        } else {
            (ordered, Vec::new())
        };
        let oit_items: Vec<Keyed> =
            oit_items.into_iter().map(|(d, k)| (d, PipelineKey { target: PassTarget::Oit, ..k })).collect();
        if oit_on {
            let samples = self.sample_count;
            if self.oit.as_ref().is_none_or(|o| !o.fits(size, samples)) {
                self.oit = Some(crate::oit::Oit::new(&self.device, size, samples));
            }
            if let Some(o) = &mut self.oit {
                o.prepare(&self.device, if hdr { HDR_FORMAT } else { self.color_format }, DEPTH_FORMAT);
            }
        }
        for (_, key) in &oit_items {
            if !self.pipelines.contains_key(key) {
                let p = self.create_pipeline(&self.shader, *key);
                self.pipelines.insert(*key, p);
            }
        }

        // Build any pipelines this frame needs (before the pass borrows them).
        let mut broken: Vec<PipelineKey> = Vec::new();
        for (_, key) in &ordered {
            match key.program {
                Some(p) => {
                    let format = if hdr { HDR_FORMAT } else { self.color_format };
                    let samples = self.sample_count;
                    let device = &self.device;
                    if self.programs[p]
                        .pipeline(
                            device,
                            primitive(key),
                            key.blend,
                            &custom::Target {
                                format,
                                depth: DEPTH_FORMAT,
                                samples,
                                cache: self.cache.as_ref().map(|c| &c.0),
                            },
                        )
                        .is_none()
                    {
                        broken.push(*key);
                    }
                }
                None if !self.pipelines.contains_key(key) => {
                    let p = self.create_pipeline(&self.shader, *key);
                    self.pipelines.insert(*key, p);
                }
                None => {}
            }
        }
        let ordered: Vec<(DrawItem, PipelineKey)> = ordered.into_iter().filter(|(_, k)| !broken.contains(k)).collect();

        // ComposedShader uniforms: X_ITE's built-ins and the fields, per draw.
        let projection = camera.projection(aspect);
        let mut field_cache: HashMap<usize, Vec<(String, Value)>> = HashMap::new();
        for (item, _) in &ordered {
            let Some((p, slot)) = item.custom else { continue };
            let fields = field_cache.entry(p).or_insert_with(|| {
                let id = self.program_of.iter().find(|(_, v)| **v == Some(p)).map_or(0, |((id, _), _)| *id);
                custom::field_values(&self.shader_sources[id as usize], &self.shader_fields)
            });
            let inputs = custom::Inputs { projection, view, model: item.model, viewport: size, fields };
            let program = &mut self.programs[p];
            let (stride, len) = (program.stride as usize, program.block.size as usize);
            let at = slot as usize * stride;
            let block = program.block.clone();
            block.fill(&mut program.staging[at..at + len], &inputs);
        }
        for program in &self.programs {
            self.queue.write_buffer(&program.buffer, 0, &program.staging);
        }

        // --- 3. record the render pass -------------------------------------
        // 🦀 Taken out for the frame (and put back before submitting): the passes below borrow it
        // while `self` is borrowed mutably for the cube faces.
        let targets = self.targets.take().expect("ensure_targets ran");
        // The ObjectId view clears to 0, "nothing there", whatever the Background says.
        let clear =
            if settings.view.is_data() { wgpu::Color::TRANSPARENT } else { clear_color(&self.background, srgb_out) };
        let sky_on = !settings.view.is_data() && self.sky.is_some();
        if let Some(sky) = self.sky.as_mut().filter(|_| sky_on) {
            let format = if hdr { HDR_FORMAT } else { self.color_format };
            sky.prepare(
                &self.device,
                &self.queue,
                view,
                camera.projection(aspect),
                format,
                self.sample_count,
                srgb_out,
            );
        }
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        if !plan.passes.is_empty() {
            if self.shadow.pipeline.is_none() {
                let cache = self.cache.as_ref().map(|c| &c.0);
                self.shadow.pipeline = Some(self.shadow.pipeline(&self.device, &self.shader, cache));
            }
            let casters: Vec<_> = casters
                .iter()
                .filter_map(|&(offset, first, mesh)| match &self.meshes[mesh] {
                    GpuMesh::Triangles { vertices, indices, index_count, .. } => Some(shadows::Caster {
                        offset,
                        instances: first..first + 1,
                        vertices,
                        indices,
                        count: *index_count,
                    }),
                    GpuMesh::Wide { .. } => None,
                })
                .fold(Vec::new(), |mut runs: Vec<shadows::Caster<'_>>, c| {
                    match runs.last_mut() {
                        Some(l) if l.offset == c.offset && l.instances.end == c.instances.start => l.instances.end += 1,
                        _ => runs.push(c),
                    }
                    runs
                });
            let timing = self.timer.as_mut().map_or((None, None), |t| t.span(timing::SHADOW));
            self.shadow.record(&mut encoder, &plan, &self.draw_bind_group, &casters, &timing);
            stats.shadow_passes = plan.passes.len() as u32;
        }
        // Rendered textures, then live reflections (which may show them): the scene pass samples both.
        if !self.rendered.is_empty() && !settings.view.is_data() {
            self.render_rendered(&mut encoder, &frame, settings, &mut stats);
        }
        if !self.generated.is_empty() && !settings.view.is_data() {
            self.render_generated(&mut encoder, &frame, settings, &mut stats);
        }
        if let Some(c) = &mut self.clusters {
            c.record(&self.queue, &mut encoder, &extra, view, proj, near, far);
        }
        if gpu_culling && let Some(gc) = &self.gpu_cull {
            let timing = self.timer.as_mut().and_then(|t| t.compute(timing::CULL));
            gc.record(&self.queue, &mut encoder, &planes, timing);
        }
        if occluding && self.occlusion.is_none() {
            self.occlusion = self.gpu_cull.as_ref().and_then(|gc| {
                crate::occlusion::Occlusion::new(&self.device, self.sample_count, gc, &self.cull_counts)
            });
        }
        let occlusion = if occluding { self.occlusion.as_mut() } else { None };
        // Phase 1 issues the opaque draws that read indirect arguments; everything else waits for phase 2.
        let n_opaque = ordered.iter().take_while(|(d, _)| !d.transparent).count();
        if let (Some(occ), Some(gc)) = (occlusion, self.gpu_cull.as_ref()) {
            let mut phase1 = vec![0u32; self.draws.len()];
            for (d, _) in &ordered[..n_opaque] {
                if indirect_draw(d, &self.meshes, self.indirect_first_instance) {
                    phase1[d.index] = 1;
                }
            }
            let vp = camera.projection(aspect) * view;
            occ.record_split(&self.device, &self.queue, &mut encoder, gc, &phase1, vp, size);
        }
        if let Some(p) = &mut self.particles {
            p.prepare(&self.device, if hdr { HDR_FORMAT } else { self.color_format }, self.sample_count);
            p.record(&self.queue, &mut encoder, camera, size);
            stats.particles = p.count();
        }
        if let Some(p) = &mut self.points {
            p.prepare(&self.device, if hdr { HDR_FORMAT } else { self.color_format }, self.sample_count);
            p.record(&self.queue, &mut encoder, camera, size, (settings.line_scale, settings.point_lod));
            stats.points_gpu = p.count();
        }
        self.volumes.prepare(&self.device, if hdr { HDR_FORMAT } else { self.color_format }, self.sample_count);
        self.volumes.write(&self.queue, camera, aspect, settings.headlight.unwrap_or(self.scene_headlight));
        stats.volumes = self.volumes.count() as u32;
        if let Some(s) = &mut self.splats {
            let target = (if hdr { HDR_FORMAT } else { self.color_format }, self.sample_count);
            s.prepare(&self.device, &self.queue, camera, size, target);
            stats.particles += s.count();
        }
        if let Some(g) = &mut self.gauss {
            g.sort = !settings.unsorted_splats;
            let target = (if hdr { HDR_FORMAT } else { self.color_format }, self.sample_count);
            // Only claim the timer slot when the pass will run (an unwritten slot would be read back).
            let ts = if g.count() > 0 { self.timer.as_mut().and_then(|t| t.compute(timing::SPLATS)) } else { None };
            g.id_view = settings.view == DebugView::ObjectId;
            g.prepare(&self.device, &self.queue, camera, size, target, hdr, ts);
        }
        let indirect = if gpu_culling { self.gpu_cull.as_ref().and_then(|g| g.args.as_ref()) } else { None };
        // Glass draws after the scene into the same targets, so the scene keeps its colour and depth.
        let glass_on = hdr && self.glass.as_ref().is_some_and(Glass::active);
        let keep = if glass_on || temporal_on { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard };
        {
            // With MSAA we draw into the multisampled texture and *resolve*
            // (average) it into the real target at the end of the pass.
            let (view, resolve_target, store) = match (&self.post, &targets.msaa) {
                (Some(post), _) if hdr => match post.scene_targets() {
                    (msaa, Some(resolve)) => (msaa, Some(resolve), keep),
                    (view, None) => (view, None, wgpu::StoreOp::Store),
                },
                (_, Some(msaa)) => (msaa, Some(target), wgpu::StoreOp::Discard),
                (_, None) => (target, None, wgpu::StoreOp::Store),
            };
            let two_phase = occluding && self.occlusion.is_some();
            let depth_store = if two_phase { wgpu::StoreOp::Store } else { keep };
            // With OIT the frame is finished (and resolved) by the composite pass, after the accumulation.
            let (scene_resolve, scene_store, scene_depth_store) = if oit_on {
                (None, wgpu::StoreOp::Store, wgpu::StoreOp::Store)
            } else {
                (resolve_target, store, depth_store)
            };
            // 🦀 The timestamp writes borrow the timer for the passes, while drawing borrows `self`:
            // take the timer out for the duration and put it back below.
            let mut timer = self.timer.take();
            let mut timestamps = timer.as_mut().and_then(|t| t.pass(timing::SCENE));
            if two_phase {
                // Phase 1: what was visible last frame, into colour and depth kept for phase 2.
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("scene (occlusion phase 1)"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: timestamps.take(),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                if let Some(sky) = self.sky.as_ref().filter(|_| sky_on) {
                    stats.draw_calls += sky.draw(&mut pass);
                }
                self.record_draws(
                    &mut pass,
                    &self.frame_bind_group,
                    &ordered[..n_opaque],
                    indirect,
                    &|_| false,
                    &mut stats,
                );
                drop(pass);
                if let (Some(occ), Some(gc)) = (&self.occlusion, &self.gpu_cull) {
                    occ.record_test(&self.device, &mut encoder, &targets.depth);
                    gc.copy_count(&mut encoder);
                }
            }
            let (load_color, load_depth) = if two_phase {
                (wgpu::LoadOp::Load, wgpu::LoadOp::Load)
            } else {
                (wgpu::LoadOp::Clear(clear), wgpu::LoadOp::Clear(1.0))
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: scene_resolve,
                    ops: wgpu::Operations { load: load_color, store: scene_store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations { load: load_depth, store: scene_depth_store }),
                    stencil_ops: None,
                }),
                timestamp_writes: timestamps,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some(sky) = self.sky.as_ref().filter(|_| sky_on && !two_phase) {
                stats.draw_calls += sky.draw(&mut pass);
            }
            if two_phase {
                // Phase 2: the newly visible opaque draws (phase 1 issued the direct ones already),
                // then every transparent one, all from the arguments the Hi-Z test wrote.
                let args2 = self.occlusion.as_ref().map(crate::occlusion::Occlusion::args2);
                let (meshes, fi) = (&self.meshes, self.indirect_first_instance);
                self.record_draws(
                    &mut pass,
                    &self.frame_bind_group,
                    &ordered[..n_opaque],
                    args2,
                    &|d| !indirect_draw(d, meshes, fi),
                    &mut stats,
                );
                if let Some(p) = self.points.as_ref().filter(|_| !settings.view.is_data()) {
                    stats.draw_calls += p.draw(&mut pass);
                }
                self.record_draws(
                    &mut pass,
                    &self.frame_bind_group,
                    &ordered[n_opaque..],
                    args2,
                    &|_| false,
                    &mut stats,
                );
            } else {
                // Opaque draws, the point clouds (opaque too), then the transparent draws.
                let (opaque, rest) = ordered.split_at(n_opaque);
                self.record_draws(&mut pass, &self.frame_bind_group, opaque, indirect, &|_| false, &mut stats);
                if let Some(p) = self.points.as_ref().filter(|_| !settings.view.is_data()) {
                    stats.draw_calls += p.draw(&mut pass);
                }
                self.record_draws(&mut pass, &self.frame_bind_group, rest, indirect, &|_| false, &mut stats);
            }
            // Glow (particles, additive splats) is not a thing anyone sees as an object: left out of ObjectId.
            let ids = settings.view.is_data();
            if let Some(p) = self.particles.as_ref().filter(|_| !ids) {
                stats.draw_calls += p.draw(&mut pass);
            }
            if !ids {
                stats.draw_calls += self.volumes.draw(&mut pass);
            }
            if let Some(s) = self.splats.as_ref().filter(|_| !ids) {
                stats.draw_calls += s.draw(&mut pass);
            }
            // Splats are labelled in ObjectId but have no single depth or normal: left out of the other AOVs.
            if let Some(g) =
                self.gauss.as_ref().filter(|_| !settings.view.is_data() || settings.view == DebugView::ObjectId)
            {
                stats.draw_calls += g.draw(&mut pass);
            }
            drop(pass);
            if let Some(oit) = self.oit.as_ref().filter(|_| oit_on) {
                // Accumulate every built-in transparent draw, tested against (not writing) the opaque depth.
                let args =
                    if two_phase { self.occlusion.as_ref().map(crate::occlusion::Occlusion::args2) } else { indirect };
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("transparency (OIT accumulation)"),
                    color_attachments: &oit.attachments(),
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                self.record_draws(&mut pass, &self.frame_bind_group, &oit_items, args, &|_| false, &mut stats);
                drop(pass);
                // Lay the average over the frame, resolve it; ComposedShader transparents follow, sorted.
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("transparency (OIT composite)"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: depth_store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                oit.composite(&mut pass, if hdr { HDR_FORMAT } else { self.color_format });
                stats.draw_calls += 1;
                drop(pass);
            }
            self.timer = timer;
        } // 🦀 the pass borrows the encoder; it must end (drop) before `finish`

        if glass_on && let (Some(g), Some(post)) = (self.glass.as_mut(), self.post.as_ref()) {
            g.record(
                &self.device,
                &self.queue,
                &mut encoder,
                post.scene_texture(),
                post.scene_targets(),
                &targets.depth,
                self.sample_count,
                camera,
                size,
                0.0,
            );
            stats.draw_calls += 2;
        }
        if temporal_on && let (Some(t), Some(post)) = (self.temporal.as_mut(), self.post.as_ref()) {
            let radius = if settings.ao_radius > 0.0 { settings.ao_radius } else { 0.04 * self.bounds.size().length() };
            let f = crate::temporal::FrameIn {
                proj: camera.projection(aspect),
                view,
                size,
                taa: settings.taa,
                ao: settings.ao,
                ao_radius: radius.max(1e-3),
            };
            let resolved = post.scene_targets().1.unwrap_or(post.scene_targets().0);
            t.record(&self.device, &self.queue, &mut encoder, &targets.depth, post.scene_texture(), resolved, &f);
        }
        if let Some(post) = self.post.as_ref().filter(|_| hdr) {
            post.run(&self.queue, &mut encoder, target, settings, self.timer.as_mut());
        }

        self.targets = Some(targets);

        // --- 4. submit -----------------------------------------------------
        if let Some(timer) = &self.timer {
            timer.resolve(&mut encoder);
        }
        self.queue.submit([encoder.finish()]);
        if let Some(timer) = &mut self.timer {
            timer.after_submit();
            stats.gpu = timer.collect().or(timer.last);
        }
        stats.cpu_ms = started.elapsed().as_secs_f32() * 1000.0;
        stats
    }

    /// What a cube face or a RenderedTexture sees from `eye`: layer 0's draws in built-in shading
    /// (opaque in batch order, then transparent far to near), less those `leave_out` names, keyed
    /// for `target` with their pipelines made.
    fn target_draws(
        &mut self,
        settings: &RenderSettings,
        eye: Vec3,
        target: PassTarget,
        leave_out: &dyn Fn(&DrawItem) -> bool,
    ) -> Vec<(DrawItem, PipelineKey)> {
        let selected = |d: &&DrawItem| {
            let shown = match self.meshes[d.mesh].topology() {
                Topology::Triangles => true,
                Topology::Lines => settings.show_lines,
                Topology::Points => settings.show_points,
            };
            shown
                && d.layer == 0
                && d.custom.is_none()
                && !leave_out(d)
                && self.guards[d.guard].iter().all(|g| self.switches[g.switch as usize] == g.child as i32)
                && self.lods[d.lod].iter().all(|t| t.active(eye))
        };
        let (mut transparent, mut opaque): (Vec<DrawItem>, Vec<DrawItem>) =
            self.draws.iter().filter(selected).partition(|d| d.transparent);
        opaque.sort_by_key(|d| (d.offset, d.first));
        transparent.sort_by(|a, b| b.center.distance_squared(eye).total_cmp(&a.center.distance_squared(eye)));
        let ordered: Vec<(DrawItem, PipelineKey)> = opaque
            .into_iter()
            .chain(transparent)
            .map(|d| {
                let m = &self.meshes[d.mesh];
                let key = PipelineKey {
                    topology: m.topology(),
                    blend: d.transparent,
                    cull: settings.cull_back_faces && m.solid(),
                    wireframe: false,
                    program: None,
                    hdr: false,
                    target,
                    extra: m.has_extra(),
                };
                (d, key)
            })
            .collect();
        for (_, key) in &ordered {
            if !self.pipelines.contains_key(key) {
                let p = self.create_pipeline(&self.shader, *key);
                self.pipelines.insert(*key, p);
            }
        }
        ordered
    }

    /// Draw every RenderedTexture due for a picture (see `rendered.rs`) from its viewpoint, the draws
    /// that show it and its excludeNodes left out.
    fn render_rendered(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &FrameUniform,
        settings: &RenderSettings,
        stats: &mut FrameStats,
    ) {
        if self.reflect.is_none() {
            self.reflect = Some(crate::reflect::Reflect::new(&self.device, &self.queue));
        }
        let Some(mut reflect) = self.reflect.take() else { return };
        let background = self.textures.background_cube().map(|c| c.view.clone());
        let jobs: Vec<RenderedJob> = self
            .rendered
            .iter()
            .filter(|j| {
                self.textures
                    .rendered_mut(j.id)
                    .is_some_and(|t| !t.rendered || j.update == x3d_scene::CubeUpdate::Always)
            })
            .cloned()
            .collect();
        // A picture can show another one: on the first frame the others hold nothing yet, so the
        // pictures are drawn twice then, the second time showing each other's first.
        let first = jobs.iter().any(|j| self.textures.rendered_mut(j.id).is_some_and(|t| !t.rendered));
        let rounds = if first && jobs.len() > 1 { 2 } else { 1 };
        let jobs: Vec<(usize, RenderedJob)> = (0..rounds).flat_map(|_| jobs.iter().cloned().enumerate()).collect();
        for (k, job) in jobs {
            let Some(target) = self.textures.rendered_mut(job.id) else { continue };
            target.rendered = true;
            let (size, color, depth) = ((target.width, target.height), target.color.clone(), target.depth.clone());
            let eye = job.viewpoint.position;
            let ordered = self
                .target_draws(settings, eye, PassTarget::Texture, &|d| job.leave_out.binary_search(&d.index).is_ok());
            let range = crate::rendered::near_far(&job.viewpoint, &self.bounds);
            let (camera, inv) = crate::rendered::frame(frame, &job.viewpoint, size, range);
            let buffer = reflect.write_camera_frame(&self.device, &self.queue, job.id, &camera);
            let group = frame_group(
                &self.device,
                &self.frame_layout,
                buffer,
                &self.shadow,
                (&self.env_view, &self.env_sampler),
                &self.projectors.view,
                self.clusters.as_ref(),
            );
            let sky = background.as_ref().map(|b| reflect.camera_sky_group(&self.device, &self.queue, k, size, inv, b));
            let clear = clear_color(&self.background, false);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("RenderedTexture"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some(sky) = &sky {
                reflect.draw_camera_sky(&mut pass, sky, k);
            }
            self.record_draws(&mut pass, &group, &ordered, None, &|_| false, stats);
            stats.draw_calls += 1;
            stats.rendered_textures += 1;
        }
        self.reflect = Some(reflect);
    }

    /// Draw the scene into the six faces of every GeneratedCubeMapTexture due for a picture (see
    /// `reflect.rs`), from the centre of the shapes that reflect it, those shapes left out.
    fn render_generated(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &FrameUniform,
        settings: &RenderSettings,
        stats: &mut FrameStats,
    ) {
        let Some(background) = self.textures.background_cube().map(|c| c.view.clone()) else { return };
        let Some(mut reflect) = self.reflect.take() else { return };
        let jobs: Vec<(u32, Vec<usize>)> = self
            .generated
            .iter()
            .take(crate::reflect::MAX_PER_FRAME)
            .filter(|(id, update, _)| {
                self.textures
                    .generated_mut(*id)
                    .is_some_and(|t| !t.rendered || *update == x3d_scene::CubeUpdate::Always)
            })
            .map(|(id, _, members)| (*id, members.clone()))
            .collect();
        for (k, (id, members)) in jobs.into_iter().enumerate() {
            let Some(target) = self.textures.generated_mut(id) else { continue };
            target.rendered = true;
            let (size, faces, depth) = (target.size, target.faces.clone(), target.depth.clone());
            let eye = members.iter().map(|&m| self.draws[m].center).sum::<Vec3>() / members.len().max(1) as f32;

            // What the cube sees: layer 0, built-in shading, everything but the shapes that reflect it.
            let ordered = self.target_draws(settings, eye, PassTarget::Cube, &|d| d.generated == Some(id));

            let range = crate::reflect::near_far(eye, &self.bounds);
            let frames: [FrameUniform; 6] =
                std::array::from_fn(|f| crate::reflect::face_frame(frame, f, eye, size, range));
            let buffers = reflect.write_frames(&self.device, &self.queue, id, &frames);
            let groups: Vec<wgpu::BindGroup> = buffers
                .iter()
                .map(|b| {
                    frame_group(
                        &self.device,
                        &self.frame_layout,
                        b,
                        &self.shadow,
                        (&self.env_view, &self.env_sampler),
                        &self.projectors.view,
                        self.clusters.as_ref(),
                    )
                })
                .collect();
            let sky = reflect.sky_group(&self.device, &self.queue, k, size, &background);
            for (f, (face, group)) in faces.iter().zip(&groups).enumerate() {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("GeneratedCubeMapTexture face"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: face,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                reflect.draw_sky(&mut pass, &sky, k, f);
                self.record_draws(&mut pass, group, &ordered, None, &|_| false, stats);
                stats.draw_calls += 1;
            }
            stats.cube_faces += 6;
        }
        self.reflect = Some(reflect);
    }

    /// Where layer `i` is drawn among the layers, back (0) to front; `None` when it is not drawn.
    fn layer_rank(&self, i: u32) -> Option<usize> {
        if self.layers.is_empty() {
            return (i == 0).then_some(0);
        }
        self.layer_order.iter().filter(|&&l| (l as usize) < crate::uniforms::MAX_LAYERS).position(|&l| l == i)
    }

    /// Each layer's camera, viewport and depth slice for this frame. The layer drawn first keeps
    /// almost the whole depth range; each later one gets a thin slice in front of the ones before.
    fn gpu_layers(
        &self,
        camera: &OrbitCamera,
        proj: glam::Mat4,
        view: glam::Mat4,
        aspect: f32,
        jitter: glam::Vec2,
    ) -> [crate::uniforms::GpuLayer; crate::uniforms::MAX_LAYERS] {
        use crate::uniforms::{GpuLayer, MAX_LAYERS};
        let mut out = [GpuLayer::PLAIN; MAX_LAYERS];
        out[0].eye = camera.eye().extend(0.0).to_array();
        out[0].view_proj = (proj * view).to_cols_array_2d();
        (out[0].fog, out[0].fog_color) = self.fog;
        if self.layers.is_empty() {
            return out;
        }
        const SLICE: f32 = 1.0 / 1024.0;
        let drawn: Vec<u32> = self.layer_order.iter().copied().filter(|&l| (l as usize) < MAX_LAYERS).collect();
        let n = drawn.len() as f32;
        let jitter = glam::Mat4::from_translation(jitter.extend(0.0));
        for (rank, &i) in drawn.iter().enumerate() {
            let layer = self.layers.get(i as usize).cloned().unwrap_or_default();
            let k = rank as f32;
            // z' = near + z·(far − near) of its slice.
            let (near, far) =
                if rank == 0 { ((n - 1.0) * SLICE, 1.0) } else { ((n - 1.0 - k) * SLICE, (n - k) * SLICE) };
            let (layer_view, layer_proj) = match layer.view_projection(aspect) {
                Some(vp) => vp,
                None => (view, camera.projection(layer.aspect(aspect))),
            };
            out[i as usize] = GpuLayer {
                view_proj: (layer.to_window() * jitter * layer_proj * layer_view).to_cols_array_2d(),
                eye: layer.eye().unwrap_or(camera.eye()).extend(0.0).to_array(),
                depth: [far - near, near, 0.0, 0.0],
                rect: layer.ndc_rect(),
                fog: if i == 0 { self.fog.0 } else { [0.0; 4] },
                fog_color: if i == 0 { self.fog.1 } else { [0.0; 4] },
            };
            if let Some(f) = layer.fog.filter(|_| i != 0) {
                out[i as usize].fog = [if f.exponential { 2.0 } else { 1.0 }, f.visibility_range, 0.0, 0.0];
                out[i as usize].fog_color = f.color.extend(1.0).to_array();
            }
        }
        out
    }

    /// Issue `ordered` (minus what `skip` rejects) into `pass`; with `indirect`, indexed draws read
    /// their instance count from it (GPU culling).
    fn record_draws(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        frame: &wgpu::BindGroup,
        ordered: &[(DrawItem, PipelineKey)],
        indirect: Option<&wgpu::Buffer>,
        skip: &dyn Fn(&DrawItem) -> bool,
        stats: &mut FrameStats,
    ) {
        pass.set_bind_group(0, frame, &[]);
        let mut current: Option<PipelineKey> = None;
        let mut next = 0;
        while next < ordered.len() {
            let (item, key) = &ordered[next];
            next += 1;
            if skip(item) {
                continue;
            }
            if let Some((p, slot)) = item.custom {
                // A ComposedShader: its own pipeline layout and uniform block.
                let program = &self.programs[p];
                if current != Some(*key) {
                    let format = if key.hdr { HDR_FORMAT } else { self.color_format };
                    let Some(pipeline) = program.get(primitive(key), key.blend, format) else { continue };
                    pass.set_pipeline(pipeline);
                    current = Some(*key);
                    stats.pipeline_switches += 1;
                }
                pass.set_bind_group(0, &program.bind_group, &[slot * program.stride]);
                if let Some(a) = item.attributes {
                    pass.set_vertex_buffer(1, self.attribute_buffers[a].slice(..));
                }
                match &self.meshes[item.mesh] {
                    GpuMesh::Triangles { vertices, indices, index_count, .. } => {
                        pass.set_vertex_buffer(0, vertices.slice(..));
                        pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                        match indirect {
                            Some(args) => pass.draw_indexed_indirect(args, item.index as u64 * 20),
                            None => pass.draw_indexed(0..*index_count, 0, 0..1),
                        }
                    }
                    GpuMesh::Wide { vertices, indices, index_count, topology: Topology::Lines, .. } => {
                        pass.set_vertex_buffer(0, vertices.slice(..));
                        pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..*index_count, 0, 0..1);
                    }
                    // Sprites: 6 vertices per point, the point as the instance.
                    GpuMesh::Wide { vertices, index_count, .. } => {
                        pass.set_vertex_buffer(0, vertices.slice(..));
                        pass.draw(0..6, 0..*index_count);
                    }
                }
                stats.draw_calls += 1;
                continue;
            }
            if current != Some(*key) {
                pass.set_pipeline(&self.pipelines[key]);
                // A ComposedShader may have used group 0: rebind the frame.
                pass.set_bind_group(0, frame, &[]);
                current = Some(*key);
                stats.pipeline_switches += 1;
            }
            pass.set_bind_group(1, &self.draw_bind_group, &[item.offset]);
            pass.set_bind_group(2, &self.materials[item.material].bind_group, &[]);
            match &self.meshes[item.mesh] {
                GpuMesh::Triangles { vertices, indices, index_count, extra, .. } => {
                    pass.set_vertex_buffer(0, vertices.slice(..));
                    if let (Some(extra), true) = (extra, key.extra) {
                        pass.set_vertex_buffer(1, extra.slice(..));
                    }
                    pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                    // 🎨 GPU-driven: the cull pass decided this draw's instance count. (Batch members past
                    // the first would need first-instance in indirect args, which WebGPU makes optional.)
                    match indirect {
                        Some(args) if item.first == 0 || self.indirect_first_instance => {
                            pass.draw_indexed_indirect(args, item.index as u64 * 20);
                        }
                        Some(_) => pass.draw_indexed(0..*index_count, 0, item.first..item.first + 1),
                        None => {
                            let start = item.first;
                            let mut end = start + 1;
                            while let Some((n, k)) = ordered.get(next)
                                && k == key
                                && n.offset == item.offset
                                && n.first == end
                                && n.custom.is_none()
                            {
                                (end, next) = (end + 1, next + 1);
                            }
                            stats.instanced += end - start - 1;
                            pass.draw_indexed(0..*index_count, 0, start..end);
                        }
                    }
                }
                // 6 vertices (one quad) × one instance per segment.
                GpuMesh::Wide { segments, count, .. } => {
                    pass.set_vertex_buffer(0, segments.slice(..));
                    pass.draw(0..6, 0..*count);
                }
            }
            stats.draw_calls += 1;
        }
    }

    /// Move the particles' clock; call once per frame before [`Renderer::render`].
    pub fn advance_particles(&mut self, scene: &Scene, seconds: f64) {
        if let Some(p) = &mut self.particles {
            p.advance(scene, seconds);
        }
        if let Some(s) = &mut self.splats {
            s.follow(scene);
        }
        self.volumes.advance(scene);
        if let Some(p) = &mut self.points {
            p.advance(scene);
        }
        if let Some(g) = &mut self.gauss {
            g.follow(scene);
        }
    }

    /// The GaussianSplats drawn as 3D Gaussians, where the GPU can draw them.
    pub fn gauss_mut(&mut self) -> Option<&mut Gauss> {
        self.gauss.as_mut()
    }

    /// Spatial Glass over the scene, with the device and queue its uploads need. Glass draws only on the HDR path.
    pub fn glass_mut(&mut self) -> (&mut Glass, &wgpu::Device, &wgpu::Queue) {
        let g = self.glass.get_or_insert_with(|| Glass::new(&self.device));
        (g, &self.device, &self.queue)
    }

    /// The GaussianSplats, where the GPU can draw them.
    pub fn splats(&self) -> Option<&Splats> {
        self.splats.as_ref()
    }

    /// As [`Renderer::splats`], with the device and queue its gravity step needs.
    pub fn splats_mut(&mut self) -> Option<(&mut Splats, &wgpu::Device, &wgpu::Queue)> {
        self.splats.as_mut().map(|s| (s, &self.device, &self.queue))
    }

    /// Can this GPU run ParticleSystems?
    pub fn supports_particles(&self) -> bool {
        self.particles.is_some()
    }

    /// Wait for the GPU and return this frame's pass times (bench, tests).
    pub fn wait_gpu_times(&mut self) -> Option<PassTimes> {
        let timer = self.timer.as_mut()?;
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        timer.collect()
    }

    /// Draws the GPU culling pass kept in the last frame (blocks).
    pub fn gpu_visible(&self) -> Option<u32> {
        self.gpu_cull.as_ref().filter(|_| self.culled_on_gpu).and_then(|g| g.visible_blocking(&self.device))
    }

    /// The budget this renderer runs under.
    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    /// Save compiled pipelines for the next run. Returns (file, bytes).
    pub fn save_pipeline_cache(&self) -> Option<(std::path::PathBuf, usize)> {
        let (cache, file) = self.cache.as_ref()?;
        match crate::pipeline_cache::save(cache, file) {
            Ok(n) => Some((file.clone(), n)),
            Err(e) => {
                log::warn!("pipeline cache {}: {e}", file.display());
                None
            }
        }
    }
}

/// How a ComposedShader draws this key's geometry.
fn primitive(key: &PipelineKey) -> Primitive {
    match key.topology {
        Topology::Triangles => Primitive::Triangles { cull: key.cull },
        Topology::Lines => Primitive::Lines,
        Topology::Points => Primitive::Sprites,
    }
}

/// Index of a LOD tag list in `lods` (0 = empty), adding it if new.
/// The order the renderer keeps a scene's lights in. The frame uniform has `slots` places; past
/// them only global point and spot lights that are on have somewhere to go (the light clusters).
/// So when there are too many, the lights nothing else can carry (directional, scoped, in another
/// layer, or casting shadows) take the uniform's places first, each group in scene order. A scene
/// that fits keeps its own order.
fn light_order(lights: &[Light], slots: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..lights.len()).collect();
    if lights.len() >= slots {
        let needs_slot = |l: &Light| {
            matches!(l.kind, x3d_scene::LightKind::Directional { .. }) || l.scope.is_some() || l.layer != 0 || l.shadows
        };
        order.sort_by_key(|&i| !needs_slot(&lights[i]));
    }
    order
}

fn intern_lod(lods: &mut Vec<Arc<[LodTag]>>, tags: &Arc<[LodTag]>) -> usize {
    if tags.is_empty() {
        return 0;
    }
    lods.push(Arc::clone(tags));
    lods.len() - 1
}

/// Index of a Switch guard list in `guards` (0 = empty), adding it if new.
fn intern_guard(guards: &mut Vec<Arc<[SwitchGuard]>>, list: &Arc<[SwitchGuard]>) -> usize {
    if list.is_empty() {
        return 0;
    }
    guards.push(Arc::clone(list));
    guards.len() - 1
}

fn mesh_hash(m: &Mesh) -> u64 {
    use std::hash::Hasher;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    h.write(bytemuck::cast_slice(&m.vertices));
    h.write(bytemuck::cast_slice(&m.indices));
    h.finish()
}

fn same_mesh(a: &Mesh, b: &Mesh) -> bool {
    a.topology == b.topology
        && a.solid == b.solid
        && a.indices == b.indices
        && bytemuck::cast_slice::<_, u8>(&a.vertices) == bytemuck::cast_slice::<_, u8>(&b.vertices)
        && a.attributes == b.attributes
        && a.fog_coords == b.fog_coords
        && a.texgen == b.texgen
        && a.texcoord_sets == b.texcoord_sets
        && a.set_texgen == b.set_texgen
        && bytemuck::cast_slice::<_, u8>(&a.extra) == bytemuck::cast_slice::<_, u8>(&b.extra)
}

fn upload(device: &wgpu::Device, mesh: &Mesh) -> GpuMesh {
    let label = mesh.label.as_str();
    let buffer = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
    };
    let v = |i: u32| mesh.vertices[i as usize];
    let segment =
        |a: u32, b: u32| Segment { a: v(a).position, b: v(b).position, color_a: v(a).color, color_b: v(b).color };
    match mesh.topology {
        Topology::Triangles => GpuMesh::Triangles {
            // COPY_DST: a morphing mesh (CoordinateInterpolator) is rewritten in place by `upload_morphs`.
            vertices: buffer(
                bytemuck::cast_slice(&mesh.vertices),
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            ),
            indices: buffer(bytemuck::cast_slice(&mesh.indices), wgpu::BufferUsages::INDEX),
            index_count: mesh.indices.len() as u32,
            solid: mesh.solid,
            extra: (mesh.extra.len() == mesh.vertices.len() && !mesh.extra.is_empty())
                .then(|| buffer(bytemuck::cast_slice(&mesh.extra), wgpu::BufferUsages::VERTEX)),
        },
        topology => {
            let segments: Vec<Segment> = match topology {
                Topology::Lines => mesh.indices.chunks_exact(2).map(|p| segment(p[0], p[1])).collect(),
                _ => mesh.indices.iter().map(|&i| segment(i, i)).collect(),
            };
            GpuMesh::Wide {
                segments: buffer(bytemuck::cast_slice(&segments), wgpu::BufferUsages::VERTEX),
                count: segments.len() as u32,
                topology,
                vertices: buffer(bytemuck::cast_slice(&mesh.vertices), wgpu::BufferUsages::VERTEX),
                indices: buffer(bytemuck::cast_slice(&mesh.indices), wgpu::BufferUsages::INDEX),
                index_count: mesh.indices.len() as u32,
            }
        }
    }
}

/// The background colour as a clear value. Clear colours are written as-is
/// into a unorm target, but *encoded* by an sRGB one, so decode first there.
fn clear_color(bg: &Background, target_is_srgb: bool) -> wgpu::Color {
    let c = bg.clear_color();
    let decode = |x: f32| {
        if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
    };
    let ch = |x: f32| f64::from(if target_is_srgb { decode(x) } else { x });
    wgpu::Color { r: ch(c.x), g: ch(c.y), b: ch(c.z), a: f64::from(c.w) }
}

/// Fall back to fewer MSAA samples if the GPU can't do what was asked.
fn supported_samples(gpu: &Gpu, format: wgpu::TextureFormat, wanted: u32) -> u32 {
    let ok =
        |f: wgpu::TextureFormat, n: u32| gpu.adapter.get_texture_format_features(f).flags.sample_count_supported(n);
    match wanted {
        0 | 1 => 1,
        n if ok(format, n) && ok(DEPTH_FORMAT, n) => n,
        n => {
            log::warn!("{n}× MSAA not supported for {format:?}; using 1×");
            1
        }
    }
}

fn frame_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame_buffer: &wgpu::Buffer,
    shadow: &ShadowMaps,
    (env_view, env_sampler): (&wgpu::TextureView, &wgpu::Sampler),
    projectors: &wgpu::TextureView,
    clusters: Option<&crate::cluster::Clusters>,
) -> wgpu::BindGroup {
    let mut entries = vec![
        wgpu::BindGroupEntry { binding: 0, resource: frame_buffer.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&shadow.sun_array) },
        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&shadow.sampler) },
        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&shadow.local_array) },
        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(env_view) },
        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(env_sampler) },
        wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(projectors) },
    ];
    if let Some(c) = clusters {
        entries.push(wgpu::BindGroupEntry { binding: 6, resource: c.lights.as_entire_binding() });
        entries.push(wgpu::BindGroupEntry { binding: 7, resource: c.grid.as_entire_binding() });
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("frame bind group"), layout, entries: &entries })
}

/// A cube texture (Rgba16Float) from per-mip, per-face half-float texels.
fn upload_env_cube(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mips: &[[Vec<[u16; 4]>; 6]],
    size: u32,
) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("environment cube"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 },
        mip_level_count: mips.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (m, faces) in mips.iter().enumerate() {
        let s = (size >> m).max(1);
        for (f, texels) in faces.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: m as u32,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: f as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(texels),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8 * s), rows_per_image: Some(s) },
                wgpu::Extent3d { width: s, height: s, depth_or_array_layers: 1 },
            );
        }
    }
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    })
}

impl Renderer {
    /// Prefilter and upload the scene's EnvironmentLight (or clear it).
    fn set_environment(&mut self, scene: &Scene) {
        let started = Instant::now();
        self.env = match scene.environment.as_ref().map(crate::environment::prepare) {
            Some(Ok(p)) => Some(p),
            Some(Err(e)) => {
                log::warn!("EnvironmentLight: {e}; drawn without it");
                None
            }
            None => None,
        };
        self.env_view = match &self.env {
            Some(p) => upload_env_cube(&self.device, &self.queue, &p.specular_mips, crate::environment::SIZE),
            None => upload_env_cube(&self.device, &self.queue, &[std::array::from_fn(|_| vec![[0u16; 4]])], 1),
        };
        if self.env.is_some() {
            log::info!(
                "EnvironmentLight: SH9 + {} prefiltered mips in {:.1} ms (CPU)",
                crate::environment::mip_levels(),
                started.elapsed().as_secs_f64() * 1e3
            );
        }
        self.frame_bind_group = frame_group(
            &self.device,
            &self.frame_layout,
            &self.frame_buffer,
            &self.shadow,
            (&self.env_view, &self.env_sampler),
            &self.projectors.view,
            self.clusters.as_ref(),
        );
    }
}

/// Does this draw take its instance count from the indirect arguments (when GPU culling)?
/// Lines and sprites are always issued directly, and so are batch members past the first
/// unless the device has INDIRECT_FIRST_INSTANCE.
fn indirect_draw(d: &DrawItem, meshes: &[GpuMesh], first_instance: bool) -> bool {
    matches!(meshes[d.mesh], GpuMesh::Triangles { .. }) && (d.custom.is_some() || d.first == 0 || first_instance)
}
