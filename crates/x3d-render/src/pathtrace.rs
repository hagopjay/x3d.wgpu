//! Truth mode: a progressive GPU path tracer for the same scenes the rasterizer draws.
//!
//! 🎨 The rasterizer is fast because it guesses: shadow maps, screen-space AO, one bounce of
//! ambient. A path tracer guesses nothing. From every pixel it follows light backwards, bounce by
//! bounce, and averages many such paths; given enough of them the picture converges to what the
//! scene's lights and materials really produce: soft contact shadows, light bleeding from one
//! surface onto the next, the sky lighting what it can see. That makes it the reference the
//! rasterizer's approximations are judged against (`x3d-view render --truth 256`), and, with the
//! denoiser, a live view (`x` in the window).
//!
//! What it traces, and how each X3D thing maps:
//!
//! - **Geometry**: every triangle draw the rasterizer would show from this eye: the chosen child of
//!   each Switch, the LOD level the camera's distance picks, in world space, under one BVH (binned
//!   SAH, built on the CPU). `solid` geometry is one-sided, as when the rasterizer culls back faces.
//!   ClipPlanes cut what lies on their negative side.
//! - **PhysicalMaterial**: the rasterizer's glTF BRDF, extensions included: Lambert + GGX (height-correlated
//!   Smith, Schlick), F0 and F90 from `KHR_materials_ior` and `_specular` (`specularColor`), the Charlie
//!   sheen lobe, and a clearcoat lobe that dims everything under it. Every lobe is importance sampled and
//!   the path weight uses the whole mixture's pdf (one-sample MIS), so the result is unbiased.
//! - **Material** (classic): X3D's own equation for direct light (diffuse `I·N·L` + Blinn-Phong
//!   `specularColor·(N·H)^(128·shininess)`, in linear light, as the rasterizer's linear colour mode), and as
//!   a Lambert + normalized Blinn-Phong surface for the light it passes on. So a classic light of intensity
//!   I lights a classic surface as a PBR light of πI would: each material keeps its own X3D convention for
//!   direct light, and indirect light stays energy conserving. `ambientIntensity` adds nothing: the bounces
//!   are the ambient.
//! - **UnlitMaterial** and shapes without a material: they emit their colour and reflect nothing.
//! - **TwoSidedMaterial**: faces seen from behind use the back fields when `separateBackColor` is set.
//! - **Textures**: base (alpha included), normal (tangent frame from the texture coordinates), metallic-
//!   roughness, emissive, with the texture transform, repeat or clamp, bilinear (nearest for PixelTexture).
//!   Vertex colours replace (classic) or tint (physical) the base colour. Occlusion textures are ignored:
//!   the tracer computes occlusion itself. The first stage stands in for a MultiTexture.
//! - **Transparency**: `transparency`, texture alpha and ColorRGBA alpha let light through stochastically
//!   (a ray passes a surface with probability 1 − alpha, straight on, as blending does), shadow rays too.
//! - **Lights**: directional, point and spot lights (attenuation, radius, beam/cut-off), headlight, all by
//!   next-event estimation with shadow rays, with X3D scoping (`global='false'` lights only their group)
//!   and per-layer lights. Past 8 lights, 2 are picked per bounce in proportion to their power, so the
//!   4,096-light scene stays cheap. Emissive surfaces light the scene by being hit.
//! - **Background**: the sky and ground gradients and the six panorama images, for camera rays and what is
//!   seen through transparent surfaces. As in the rasterizer, the Background lights nothing.
//! - **EnvironmentLight**: its cube map at full resolution (colour × intensity, rotation) is the light from
//!   every direction a bounce escapes to.
//! - **Fog**: the scene's Fog (linear or exponential), or the LocalFog around a shape, blends what the camera
//!   ray first hits toward the fog colour, as X3D defines it (display colours, as in the rasterizer); the
//!   Background stays clear.
//! - **Viewpoints**: perspective and OrthoViewpoint.
//! - **Output**: exposure, then the rasterizer's tone map (off, ACES, AgX), then sRGB.
//!
//! **Not traced** (the rasterizer still draws them): lines and points, volumes, Gaussian splats, particles,
//! ComposedShader programs (their material's fields are used), TextureProjectors, FillProperties hatching,
//! FogCoordinate depths, 3D and movie textures, RenderedTextures, texture coordinate sets past the first,
//! and texture coordinate generators other than COORD.
//!
//! The denoiser ([`Denoiser`]) is an edge-avoiding à-trous wavelet filter (Dammertz et al. 2010) on the
//! demodulated running mean, steered by the albedo, normal and depth of the first hit and by each pixel's
//! own variance: strong at a few samples, fading out as the variance falls.

use std::collections::HashMap;
use std::path::PathBuf;

use glam::{Mat3, Mat4, Vec3, Vec4};
use x3d_scene::{LightKind, Scene, Topology};

use crate::camera::OrbitCamera;
use crate::renderer::ToneMap;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuTri {
    /// xyz positions; v0.w = material index, v1.w = flags (both as bits).
    v: [[f32; 4]; 3],
    n: [[f32; 4]; 3],
    /// xy texture coordinate (after the texture transform), z = RGBA8 vertex colour (as bits).
    t: [[f32; 4]; 3],
}

/// Triangle flags (`v1.w`).
const TRI_TEST: u32 = 1; // the material can let rays through (alpha) or cut them (clip planes)
const TRI_SOLID: u32 = 2; // one-sided: back faces are not hit

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuNode {
    min: [f32; 3],
    /// Leaf: first triangle. Inner: the right child (the left one follows this node).
    index: u32,
    max: [f32; 3],
    /// Triangles in a leaf; 0 for an inner node.
    count: u32,
}

/// Material flags (record row 6, x).
const MAT_PHYSICAL: u32 = 1;
const MAT_UNLIT: u32 = 2;
const MAT_VERTEX_COLORS: u32 = 4;
const MAT_ALPHA: u32 = 8;
const MAT_BACK: u32 = 16;
const MAT_CLIPPED: u32 = 32;

/// vec4s per material record in the table. See `pathtrace.wgsl` for the rows.
const MAT_ROWS: usize = 10;
/// vec4s per light record.
const LIGHT_ROWS: usize = 5;
/// Past this many lights in a light list, each bounce samples [`LIGHT_SAMPLES`] of them by power instead of all.
pub const ALL_LIGHTS_UP_TO: usize = 8;
pub const LIGHT_SAMPLES: u32 = 2;
/// Reflection modes (material row 9, z).
const REFLECT_FACES: u32 = 1; // ComposedCubeMapTexture / ImageCubeMapTexture: the six images along R
const REFLECT_BACKGROUND: u32 = 2; // the Background's cube
const REFLECT_MIRROR: u32 = 3; // GeneratedCubeMapTexture: the scene itself, so a mirror
/// ClipPlanes the tracer can hold (the rasterizer's limit too).
const MAX_CLIPS: usize = 8;
/// LocalFogs the tracer holds (the rasterizer's limit too).
const MAX_LOCAL_FOGS: usize = 4;
/// Background gradient entries.
const MAX_GRADIENT: usize = 8;
/// The longest texture side kept; larger images are resized down.
const MAX_TEXTURE_SIDE: u32 = 2048;
/// All textures together, in texels (RGBA8): 96 MiB, inside every GPU's storage binding limit.
const TEXEL_BUDGET: usize = 24 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    inv_view_proj: [[f32; 4]; 4],
    /// The camera position; w = 1 for a parallel (OrthoViewpoint) projection.
    eye: [f32; 4],
    /// The camera's forward direction (the headlight's), w = 1 if the headlight is on.
    forward: [f32; 4],
    /// width, height, frame index, light count
    dims: [u32; 4],
    /// max bounces, tone map (0 off, 1 ACES, 2 AgX), triangle count, random seed
    opts: [u32; 4],
    /// table offsets: lights, texture infos; sky colour count, ground colour count
    layout: [u32; 4],
    /// Background panorama faces (+X −X +Y −Y | +Z −Z): texture index + 1, 0 = none.
    pano: [[u32; 4]; 2],
    /// EnvironmentLight cube faces, as `pano`; env[1].z = 1 when there is one.
    env: [[u32; 4]; 2],
    /// EnvironmentLight colour × intensity.
    env_color: [f32; 4],
    /// World → environment lookup rotation.
    env_rot: [[f32; 4]; 4],
    /// x exposure, y fog visibility range (0 = no fog), z = 1 exponential fog, w unused
    look: [f32; 4],
    /// The fog colour (a display value: X3D's fog blends display colours, as the rasterizer does).
    fog_color: [f32; 4],
    /// Sky colours (display values) from the zenith down, w = the angle (from the zenith) where each one sits.
    sky: [[f32; 4]; MAX_GRADIENT],
    /// Ground colours (display values) from the nadir up, w = the angle (from the nadir).
    ground: [[f32; 4]; MAX_GRADIENT],
    /// World-space clip planes: keep what has dot(xyz, p) + w ≥ 0.
    clips: [[f32; 4]; MAX_CLIPS],
    /// The light grid: its box (lo.w = cells per axis, 0 = one global list only).
    grid_lo: [f32; 4],
    grid_hi: [f32; 4],
    /// table offsets: extras (MultiTexture and reflection blocks), grid cells, grid entries; -
    offsets2: [u32; 4],
    /// LocalFogs, two rows each: (visibility range, 1 = exponential) and the colour (display value).
    local_fogs: [[f32; 4]; 2 * MAX_LOCAL_FOGS],
}

/// How to render a truth image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TruthOptions {
    /// Samples per pixel.
    pub spp: u32,
    pub exposure: f32,
    pub headlight: bool,
    pub tone_map: ToneMap,
    /// Run the à-trous denoiser over the result.
    pub denoise: bool,
    /// The longest path, in bounces.
    pub bounces: u32,
}

impl Default for TruthOptions {
    fn default() -> Self {
        Self { spp: 64, exposure: 1.0, headlight: true, tone_map: ToneMap::Off, denoise: false, bounces: 8 }
    }
}

/// A scene flattened for the path tracer (CPU side): triangles, BVH, material/light/texture table, texels.
#[derive(Debug, Default)]
pub struct Geometry {
    tris: Vec<GpuTri>,
    nodes: Vec<GpuNode>,
    /// Materials, then lights, then texture infos, as vec4s.
    table: Vec<[f32; 4]>,
    texels: Vec<u32>,
    lights_at: u32,
    textures_at: u32,
    extras_at: u32,
    cells_at: u32,
    entries_at: u32,
    grid: (Vec3, Vec3, u32),
    light_count: u32,
    /// Index + 1 of each panorama / environment face in the texture list.
    pano: [u32; 6],
    env: Option<[u32; 6]>,
    /// The scene-wide constants of [`Params`]: background, fog, environment, clip planes.
    look: Look,
    /// Draws left out, and why (for the log and the tests).
    pub skipped: Vec<String>,
}

#[derive(Debug, Default, Clone, Copy)]
struct Look {
    sky: [[f32; 4]; MAX_GRADIENT],
    ground: [[f32; 4]; MAX_GRADIENT],
    sky_count: u32,
    ground_count: u32,
    fog: Option<(Vec3, f32, bool)>,
    env_color: Vec3,
    env_rot: Mat4,
    clips: [[f32; 4]; MAX_CLIPS],
    local_fogs: [[f32; 4]; 2 * MAX_LOCAL_FOGS],
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn srgb3(c: Vec3) -> Vec3 {
    Vec3::new(srgb_to_linear(c.x), srgb_to_linear(c.y), srgb_to_linear(c.z))
}

fn lum(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

fn bits(u: u32) -> f32 {
    f32::from_bits(u)
}

/// Decoded images, each once, packed into one texel array.
#[derive(Default)]
struct TextureSet {
    images: Vec<(image::RgbaImage, u32)>, // picture, flags (1 repeat s, 2 repeat t, 4 nearest, 8 mirror s, 16 mirror t)
    by_key: HashMap<(PathBuf, u32), u32>,
    alpha: Vec<bool>,
}

impl TextureSet {
    /// Index + 1 of the texture, or 0 when it can't be had (missing file, rendered or generated target).
    fn add(&mut self, t: &x3d_scene::TextureRef) -> u32 {
        if t.rendered_id().is_some() {
            return 0;
        }
        let flags = u32::from(t.repeat_s)
            | u32::from(t.repeat_t) << 1
            | u32::from(t.nearest) << 2
            | u32::from(t.repeat_s && t.mirror[0]) << 3
            | u32::from(t.repeat_t && t.mirror[1]) << 4;
        let key = (t.path.clone(), flags);
        if let Some(&i) = self.by_key.get(&key) {
            return i;
        }
        let decoded = match &t.inline {
            Some(bytes) => image::load_from_memory(bytes),
            None => image::open(&t.path),
        };
        let id = match decoded {
            Ok(img) => {
                let mut img = img.to_rgba8();
                let (w, h) = img.dimensions();
                if w.max(h) > MAX_TEXTURE_SIDE {
                    let s = MAX_TEXTURE_SIDE as f32 / w.max(h) as f32;
                    let (nw, nh) = (((w as f32 * s) as u32).max(1), ((h as f32 * s) as u32).max(1));
                    img = image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Triangle);
                }
                self.alpha.push(img.pixels().any(|p| p[3] < 250));
                self.images.push((img, flags));
                self.images.len() as u32
            }
            Err(e) => {
                log::warn!("truth mode: texture {}: {e}", t.path.display());
                0
            }
        };
        self.by_key.insert(key, id);
        id
    }

    fn has_alpha(&self, id: u32) -> bool {
        id > 0 && self.alpha[id as usize - 1]
    }

    /// Texel array and one info row per texture: (offset, width, height, flags).
    fn pack(mut self) -> (Vec<u32>, Vec<[u32; 4]>) {
        // Over budget: halve everything until it fits.
        loop {
            let total: usize = self.images.iter().map(|(i, _)| i.len() / 4).sum();
            if total <= TEXEL_BUDGET {
                break;
            }
            log::warn!("truth mode: {total} texels is past the budget; halving every texture");
            for (img, _) in &mut self.images {
                let (w, h) = img.dimensions();
                *img =
                    image::imageops::resize(img, (w / 2).max(1), (h / 2).max(1), image::imageops::FilterType::Triangle);
            }
        }
        let mut texels = Vec::new();
        let mut infos = Vec::new();
        for (img, flags) in &self.images {
            infos.push([texels.len() as u32, img.width(), img.height(), *flags]);
            texels.extend(img.pixels().map(|p| u32::from_le_bytes(p.0)));
        }
        (texels, infos)
    }
}

impl Geometry {
    pub fn triangles(&self) -> usize {
        self.tris.len()
    }
    pub fn nodes(&self) -> usize {
        self.nodes.len()
    }
    pub fn lights(&self) -> usize {
        self.light_count as usize
    }
    /// Texels uploaded (all textures).
    pub fn texels(&self) -> usize {
        self.texels.len()
    }

    /// Flatten `scene` as seen from `eye` (which picks LOD levels).
    pub fn from_scene(scene: &Scene, eye: Vec3) -> Self {
        let mut textures = TextureSet::default();
        let mut skipped = Vec::new();

        // --- lights, and the scope keys they light ---------------------------------------
        // A key is (layer, scope): a draw is reached by a light whose layer it is in and, for a scoped
        // light, whose group holds it. Each key is one bit of a 32-bit mask (past 32 keys, the rest share
        // the last bit, lighting a little more than they should).
        let lights: Vec<&x3d_scene::Light> = scene.lights.iter().filter(|l| l.on).collect();
        let mut keys: Vec<(u32, Option<u32>)> = Vec::new();
        let mut light_bit = Vec::with_capacity(lights.len());
        for l in &lights {
            let k = (l.layer, l.scope);
            let i = keys.iter().position(|&q| q == k).unwrap_or_else(|| {
                keys.push(k);
                keys.len() - 1
            });
            light_bit.push(1u32 << i.min(31));
        }
        if keys.len() > 32 {
            log::warn!("truth mode: {} light scopes; past 32 some lights reach more than their group", keys.len());
        }
        let draw_mask = |d: &x3d_scene::Draw| -> u32 {
            keys.iter()
                .enumerate()
                .filter(|(_, (layer, scope))| *layer == d.layer && scope.is_none_or(|s| d.scopes.contains(&s)))
                .fold(0u32, |m, (i, _)| m | 1u32 << i.min(31))
        };

        // --- clip planes -----------------------------------------------------------------
        let mut look = Look { env_rot: Mat4::IDENTITY, ..Default::default() };
        for (i, c) in scene.clip_planes.iter().enumerate().take(MAX_CLIPS) {
            let world = scene.nodes.get(c.node as usize).map_or(Mat4::IDENTITY, |n| n.world);
            look.clips[i] = if c.enabled { c.world(world).to_array() } else { [0.0, 0.0, 0.0, 1.0] };
        }
        if scene.clip_planes.len() > MAX_CLIPS {
            skipped.push(format!("{} ClipPlanes past the first {MAX_CLIPS}", scene.clip_planes.len() - MAX_CLIPS));
        }

        // --- draws -----------------------------------------------------------------------
        let mut tris = Vec::new();
        let mut mats: Vec<[[f32; 4]; MAT_ROWS]> = Vec::new();
        let mut extras: Vec<[f32; 4]> = Vec::new();
        for draw in &scene.draws {
            if draw.mesh.topology != Topology::Triangles {
                continue; // lines and points have no surface to bounce off
            }
            let switched_on =
                draw.switches.iter().all(|g| scene.switches.get(g.switch as usize) == Some(&(g.child as i32)));
            if !switched_on || !draw.lod.iter().all(|t| t.active(eye)) {
                continue;
            }
            let m = &draw.material;
            if m.transparency >= 1.0 || draw.mesh.indices.is_empty() {
                continue;
            }
            if m.shader.is_some() {
                skipped.push(format!("{}: ComposedShader (traced with its material)", draw.mesh.label));
            }
            let mut clip_mask = 0u32;
            for &c in draw.clips.iter() {
                if (c as usize) < MAX_CLIPS && scene.clip_planes.get(c as usize).is_some_and(|p| p.enabled) {
                    clip_mask |= 1 << c;
                }
            }
            let (mut record, alpha_maybe) =
                material_record(m, draw, &mut textures, &mut extras, draw_mask(draw), clip_mask);
            // The LocalFog around the draw replaces the scene's Fog on it.
            if let Some(f) = draw.fog.filter(|&f| (f as usize) < MAX_LOCAL_FOGS) {
                record[7][2] = bits(f + 1);
            }
            let mat = mats.len() as u32;
            mats.push(record);
            if let Some(back) = m.back.filter(|b| b.separate) {
                // The back fields as a classic material of their own, right after the front.
                let mut r = record;
                r[0] = srgb3(back.diffuse).extend(0.0).to_array();
                r[1] = srgb3(back.emissive).extend(1.0).to_array();
                r[2] = srgb3(back.specular).extend((back.shininess * 128.0).max(1.0)).to_array();
                r[3][3] = 1.0 - back.transparency;
                r[7] = [1.0, 0.0, record[7][2], 0.0];
                r[8] = [0.0; 4];
                r[9] = [0.0; 4];
                let flags = r[6][0].to_bits() & !(MAT_PHYSICAL | MAT_BACK)
                    | if back.transparency > 0.0 { MAT_ALPHA } else { 0 };
                r[6][0] = bits(flags);
                mats[mat as usize][6][1] = bits(mat + 1);
                mats.push(r);
            }
            let test = alpha_maybe || clip_mask != 0 || m.back.is_some_and(|b| b.separate && b.transparency > 0.0);
            let tri_flags = (u32::from(test) * TRI_TEST) | (u32::from(draw.mesh.solid) * TRI_SOLID);

            let to_world = draw.transform;
            let normal_m = Mat3::from_mat4(to_world).inverse().transpose();
            let flip = to_world.determinant() < 0.0;
            let tm = m.texture_matrix;
            let v = &draw.mesh.vertices;
            for t in draw.mesh.indices.chunks_exact(3) {
                let mut idx = [t[0] as usize, t[1] as usize, t[2] as usize];
                if idx.iter().any(|&i| i >= v.len()) {
                    continue;
                }
                if flip {
                    idx.swap(1, 2);
                }
                let p = idx.map(|i| to_world.transform_point3(Vec3::from(v[i].position)));
                let n = idx.map(|i| (normal_m * Vec3::from(v[i].normal)).normalize_or_zero());
                let uv = idx.map(|i| {
                    let tc = tm * Vec3::from(v[i].texcoord).extend(1.0);
                    let c = v[i].color.map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8);
                    [tc.x, tc.y, bits(u32::from_le_bytes(c)), 0.0]
                });
                let mut tri =
                    GpuTri { v: p.map(|p| p.extend(0.0).to_array()), n: n.map(|n| n.extend(0.0).to_array()), t: uv };
                tri.v[0][3] = bits(mat);
                tri.v[1][3] = bits(tri_flags);
                tris.push(tri);
            }
        }

        // --- background, environment, fog --------------------------------------------------
        let bg = &scene.background;
        let mut pano = [0u32; 6];
        for (slot, face) in pano.iter_mut().zip(&bg.panorama) {
            if let Some(t) = face {
                *slot = textures.add(t);
            }
        }
        // Gradient colours stay display values: browsers interpolate them so (the shader decodes the result).
        for (i, c) in bg.sky_colors.iter().take(MAX_GRADIENT).enumerate() {
            let angle = if i == 0 { 0.0 } else { bg.sky_angles.get(i - 1).copied().unwrap_or(std::f32::consts::PI) };
            look.sky[i] = c.extend(angle).to_array();
            look.sky_count = i as u32 + 1;
        }
        for (i, c) in bg.ground_colors.iter().take(MAX_GRADIENT).enumerate() {
            let angle = if i == 0 { 0.0 } else { bg.ground_angles.get(i - 1).copied().unwrap_or(0.0) };
            look.ground[i] = c.extend(angle).to_array();
            look.ground_count = i as u32 + 1;
        }
        let env = scene.environment.as_ref().filter(|e| e.on).and_then(|e| {
            let cube = e.specular.as_ref().or(e.diffuse.as_ref())?;
            look.env_color = e.color * e.intensity;
            look.env_rot = Mat4::from_quat(e.rotation.inverse());
            let faces = cube.faces.each_ref().map(|f| textures.add(f));
            faces.iter().all(|&f| f > 0).then_some(faces)
        });
        for (i, f) in scene.local_fogs.iter().take(MAX_LOCAL_FOGS).enumerate() {
            look.local_fogs[2 * i] = [f.visibility_range.max(0.0), f32::from(u8::from(f.exponential)), 0.0, 0.0];
            look.local_fogs[2 * i + 1] = f.color.extend(1.0).to_array();
        }
        look.fog = scene
            .fog
            .as_ref()
            .filter(|f| f.visibility_range > 0.0)
            .map(|f| (f.color, f.visibility_range, f.exponential));

        // --- the table ---------------------------------------------------------------------
        let mut table: Vec<[f32; 4]> = mats.iter().flatten().copied().collect();
        if table.is_empty() {
            table.push([0.0; 4]);
        }
        let extras_at = table.len() as u32;
        table.extend(extras);
        let lights_at = table.len() as u32;
        for (l, bit) in lights.iter().zip(&light_bit) {
            table.extend(light_record(l, *bit));
        }
        let bounds = tris
            .iter()
            .map(tri_bounds)
            .fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(a, b), (c, d)| (a.min(c), b.max(d)));
        let grid = LightGrid::build(&lights, bounds);
        let cells_at = table.len() as u32;
        table.extend(grid.cells.iter().map(|c| [bits(c[0]), bits(c[1]), 0.0, 0.0]));
        let entries_at = table.len() as u32;
        table.extend(grid.entries.iter().map(|&(i, cdf)| [bits(i), cdf, 0.0, 0.0]));
        let textures_at = table.len() as u32;
        let (texels, infos) = textures.pack();
        table.extend(infos.iter().map(|i| i.map(bits)));

        let nodes = build_bvh(&mut tris);
        Self {
            tris,
            nodes,
            table,
            texels,
            lights_at,
            textures_at,
            extras_at,
            cells_at,
            entries_at,
            grid: (grid.lo, grid.hi, grid.n),
            light_count: lights.len() as u32,
            pano,
            env,
            look,
            skipped,
        }
    }
}

/// A draw's material as table rows (see `pathtrace.wgsl`), and whether rays may pass it (alpha).
fn material_record(
    m: &x3d_scene::Material,
    draw: &x3d_scene::Draw,
    textures: &mut TextureSet,
    extras: &mut Vec<[f32; 4]>,
    light_mask: u32,
    clip_mask: u32,
) -> ([[f32; 4]; MAT_ROWS], bool) {
    let t = &m.textures;
    let tex = [t.base.as_ref(), t.normal.as_ref(), t.metallic_roughness.as_ref(), t.emissive.as_ref()]
        .map(|r| r.map_or(0, |r| textures.add(r)));
    let vertex_colors = draw.mesh.has_colors;
    let vertex_alpha = vertex_colors && draw.mesh.vertices.iter().any(|v| v.color[3] < 0.999);
    // MultiTexture: factor, stage count, then per stage (rgb mode, alpha mode, flags, texture) and the two
    // rows of its transform that make (s, t).
    let mut multi_at = 0u32;
    let mut multi_alpha = false;
    if let Some(mt) = &t.multi {
        multi_at = extras.len() as u32 + 1;
        let stages: Vec<_> = mt.0.stages.iter().take(x3d_scene::scene::MAX_STAGES).collect();
        extras.push(mt.0.factor.to_array());
        extras.push([bits(stages.len() as u32), 0.0, 0.0, 0.0]);
        for st in stages {
            let id = textures.add(&st.texture);
            multi_alpha |= textures.has_alpha(id);
            let s = &st.stage;
            let flags = u32::from(s.factor_source)
                | u32::from(s.complement) << 1
                | u32::from(s.alpha_replicate) << 2
                | u32::from(s.diffuse_source) << 3
                | u32::from(s.specular_source) << 4
                | u32::from(st.texture.repeat_s) << 5
                | u32::from(st.texture.repeat_t) << 6;
            extras.push([bits(s.rgb as u32), bits(s.alpha as u32), bits(flags), bits(id)]);
            extras.push(st.matrix.row(0).to_array());
            extras.push(st.matrix.row(1).to_array());
        }
    }
    // A cube map texture: what the surface shows along the reflected view ray.
    let mut reflect = [0u32; 8];
    match &t.reflection {
        Some(x3d_scene::scene::Reflection::Faces(cube)) => {
            let faces = cube.faces.each_ref().map(|f| textures.add(f));
            if faces.iter().all(|&f| f > 0) {
                reflect[..6].copy_from_slice(&faces);
                reflect[6] = REFLECT_FACES;
            }
        }
        Some(x3d_scene::scene::Reflection::Background) => reflect[6] = REFLECT_BACKGROUND,
        Some(x3d_scene::scene::Reflection::Generated(_)) => reflect[6] = REFLECT_MIRROR,
        None => {}
    }
    reflect[7] = u32::from(t.reflect_add);
    let alpha_maybe = m.transparency > 0.0 || textures.has_alpha(tex[0]) || vertex_alpha || multi_alpha;
    let mut flags = (u32::from(vertex_colors) * MAT_VERTEX_COLORS) | (u32::from(alpha_maybe) * MAT_ALPHA);
    if clip_mask != 0 {
        flags |= MAT_CLIPPED;
    }
    if m.back.is_some_and(|b| b.separate) {
        flags |= MAT_BACK;
    }
    let alpha = 1.0 - m.transparency;
    let mut r = [[0.0f32; 4]; MAT_ROWS];
    if m.unlit {
        flags |= MAT_UNLIT;
        // Unlit colours are display values, as for classic materials.
        r[0] = Vec4::ZERO.to_array();
        r[1] = srgb3(m.emissive).extend(1.0).to_array();
        r[3] = [1.5, 0.0, 0.0, alpha];
    } else if let Some(p) = &m.pbr {
        flags |= MAT_PHYSICAL;
        r[0] = m.diffuse.extend(p.metallic).to_array();
        r[1] = m.emissive.extend(p.roughness).to_array();
        r[2] = p.specular_color.extend(p.specular).to_array();
        r[3] = [p.ior, p.clearcoat, p.clearcoat_roughness, alpha];
        r[4] = p.sheen_color.extend(p.sheen_roughness).to_array();
        r[7] = [p.normal_scale, bits(multi_at), 0.0, 0.0];
    } else {
        r[0] = srgb3(m.diffuse).extend(0.0).to_array();
        r[1] = srgb3(m.emissive).extend(1.0).to_array();
        r[2] = srgb3(m.specular).extend((m.shininess * 128.0).max(1.0)).to_array();
        r[3] = [1.5, 0.0, 0.0, alpha];
        r[7] = [1.0, bits(multi_at), 0.0, 0.0];
    }
    if m.unlit {
        r[7] = [1.0, bits(multi_at), 0.0, 0.0];
    }
    r[8] = [reflect[0], reflect[1], reflect[2], reflect[3]].map(bits);
    r[9] = [reflect[4], reflect[5], reflect[6], reflect[7]].map(bits);
    r[5] = tex.map(bits);
    r[6] = [bits(flags), bits(0), bits(light_mask), bits(clip_mask)];
    (r, alpha_maybe)
}

fn light_record(l: &x3d_scene::Light, bit: u32) -> [[f32; 4]; LIGHT_ROWS] {
    let c = l.color;
    let extra = [bits(bit), 0.0, l.intensity, 0.0];
    match l.kind {
        LightKind::Directional { direction } => [
            c.extend(0.0).to_array(),
            [0.0, 0.0, 0.0, f32::MAX],
            direction.normalize_or(Vec3::NEG_Z).extend(0.0).to_array(),
            [1.0, 0.0, 0.0, 0.0],
            extra,
        ],
        LightKind::Point { location, attenuation, radius } => [
            c.extend(1.0).to_array(),
            location.extend(radius).to_array(),
            [0.0, 0.0, -1.0, 0.0],
            attenuation.extend(0.0).to_array(),
            extra,
        ],
        LightKind::Spot { location, direction, attenuation, radius, beam_width, cut_off_angle } => [
            c.extend(2.0).to_array(),
            location.extend(radius).to_array(),
            direction.normalize_or(Vec3::NEG_Z).extend(beam_width).to_array(),
            attenuation.extend(cut_off_angle).to_array(),
            extra,
        ],
    }
}

// --- light grid -----------------------------------------------------------------

/// Which lights can reach each cell of a grid over the geometry. A point or spot light reaches nothing past its
/// `radius`, so a shading point needs only its cell's list plus the global list (directional lights and
/// lights that cover most of the grid); lights outside both add exactly nothing there. Each list carries a
/// power CDF, so lists past [`ALL_LIGHTS_UP_TO`] lights are sampled in proportion to power.
#[derive(Debug, Default)]
struct LightGrid {
    lo: Vec3,
    hi: Vec3,
    /// Cells per axis; 0 = no grid, everything in the global list.
    n: u32,
    /// (first entry, count) per cell, x fastest; the last one is the global list.
    cells: Vec<[u32; 2]>,
    /// (light, cumulative power within its list).
    entries: Vec<(u32, f32)>,
}

impl LightGrid {
    fn build(lights: &[&x3d_scene::Light], (lo, hi): (Vec3, Vec3)) -> Self {
        let many = lights.len() > ALL_LIGHTS_UP_TO && lo.cmple(hi).all();
        let n = if many { ((lights.len() as f32).cbrt() * 1.5).round().clamp(2.0, 24.0) as u32 } else { 0 };
        let (lo, hi) = if many { (lo - Vec3::splat(1e-3), hi + Vec3::splat(1e-3)) } else { (Vec3::ZERO, Vec3::ZERO) };
        let cell_count = (n * n * n) as usize;
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); cell_count + 1];
        let size = (hi - lo) / n.max(1) as f32;
        let cell_of = |p: Vec3| ((p - lo) / size).floor().clamp(Vec3::ZERO, Vec3::splat(n as f32 - 1.0)).as_uvec3();
        for (i, l) in lights.iter().enumerate() {
            let sphere = match l.kind {
                LightKind::Point { location, radius, .. } | LightKind::Spot { location, radius, .. } => {
                    Some((location, radius))
                }
                LightKind::Directional { .. } => None,
            };
            let Some((c, r)) = sphere.filter(|_| n > 0) else {
                lists[cell_count].push(i as u32);
                continue;
            };
            if (c + r).cmplt(lo).any() || (c - r).cmpgt(hi).any() {
                continue; // reaches no geometry at all
            }
            let (a, b) = (cell_of(c - r), cell_of(c + r));
            let covered = (b - a + 1).element_product() as usize;
            if covered * 2 > cell_count {
                lists[cell_count].push(i as u32);
                continue;
            }
            for z in a.z..=b.z {
                for y in a.y..=b.y {
                    for x in a.x..=b.x {
                        // Only cells the sphere really touches.
                        let cmin = lo + size * Vec3::new(x as f32, y as f32, z as f32);
                        let nearest = c.clamp(cmin, cmin + size);
                        if nearest.distance_squared(c) <= r * r {
                            lists[((z * n + y) * n + x) as usize].push(i as u32);
                        }
                    }
                }
            }
        }
        let power = |i: u32| lum(lights[i as usize].color) * lights[i as usize].intensity.max(0.0) + 1e-6;
        let mut cells = Vec::with_capacity(lists.len());
        let mut entries = Vec::new();
        for list in &lists {
            cells.push([entries.len() as u32, list.len() as u32]);
            let total: f32 = list.iter().map(|&i| power(i)).sum();
            let mut cdf = 0.0;
            for &i in list {
                cdf += power(i) / total;
                entries.push((i, cdf));
            }
        }
        Self { lo, hi, n, cells, entries }
    }
}

// --- BVH --------------------------------------------------------------------

fn tri_bounds(t: &GpuTri) -> (Vec3, Vec3) {
    let p = t.v.map(|v| Vec3::new(v[0], v[1], v[2]));
    (p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2]))
}

fn area(min: Vec3, max: Vec3) -> f32 {
    let d = (max - min).max(Vec3::ZERO);
    d.x * d.y + d.y * d.z + d.z * d.x
}

/// Binned SAH (12 bins per axis), leaves of at most 4 triangles. Reorders `tris`.
fn build_bvh(tris: &mut [GpuTri]) -> Vec<GpuNode> {
    let mut nodes = Vec::with_capacity(tris.len() * 2);
    if tris.is_empty() {
        nodes.push(GpuNode { min: [0.0; 3], index: 0, max: [0.0; 3], count: 0 });
        return nodes;
    }
    let bounds: Vec<(Vec3, Vec3)> = tris.iter().map(tri_bounds).collect();
    let mut order: Vec<usize> = (0..tris.len()).collect();
    build(&mut nodes, &bounds, &mut order, 0, 0);
    let sorted: Vec<GpuTri> = order.iter().map(|&i| tris[i]).collect();
    tris.copy_from_slice(&sorted);
    nodes
}

/// The traversal stack in the shader holds 64 entries; past this depth a node stays a (big) leaf.
const MAX_DEPTH: u32 = 60;

fn build(nodes: &mut Vec<GpuNode>, bounds: &[(Vec3, Vec3)], order: &mut [usize], first: usize, depth: u32) -> usize {
    let me = nodes.len();
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    let (mut clo, mut chi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for &i in order.iter() {
        let (a, b) = bounds[i];
        lo = lo.min(a);
        hi = hi.max(b);
        let c = (a + b) * 0.5;
        clo = clo.min(c);
        chi = chi.max(c);
    }
    nodes.push(GpuNode { min: lo.to_array(), index: first as u32, max: hi.to_array(), count: order.len() as u32 });
    if order.len() <= 4 || depth >= MAX_DEPTH {
        return me;
    }
    const BINS: usize = 12;
    let mut best = (f32::MAX, 0usize, 0usize); // cost, axis, split bin
    let extent = chi - clo;
    for axis in 0..3 {
        if extent[axis] <= 1e-9 {
            continue;
        }
        let mut bin_lo = [Vec3::splat(f32::MAX); BINS];
        let mut bin_hi = [Vec3::splat(f32::MIN); BINS];
        let mut bin_n = [0usize; BINS];
        let bin_of = |c: f32| (((c - clo[axis]) / extent[axis] * BINS as f32) as usize).min(BINS - 1);
        for &i in order.iter() {
            let (a, b) = bounds[i];
            let k = bin_of((a[axis] + b[axis]) * 0.5);
            bin_lo[k] = bin_lo[k].min(a);
            bin_hi[k] = bin_hi[k].max(b);
            bin_n[k] += 1;
        }
        for split in 1..BINS {
            let side = |r: std::ops::Range<usize>| {
                let (mut l, mut h, mut n) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN), 0);
                for k in r {
                    l = l.min(bin_lo[k]);
                    h = h.max(bin_hi[k]);
                    n += bin_n[k];
                }
                (l, h, n)
            };
            let (l0, h0, n0) = side(0..split);
            let (l1, h1, n1) = side(split..BINS);
            if n0 == 0 || n1 == 0 {
                continue;
            }
            let cost = area(l0, h0) * n0 as f32 + area(l1, h1) * n1 as f32;
            if cost < best.0 {
                best = (cost, axis, split);
            }
        }
    }
    let leaf_cost = area(lo, hi) * order.len() as f32;
    let mid = if best.0 < leaf_cost || order.len() > 16 {
        if best.0 == f32::MAX {
            order.len() / 2 // all centroids equal: split in half
        } else {
            let (axis, split) = (best.1, best.2);
            let key = |i: &usize| {
                let (a, b) = bounds[*i];
                ((((a[axis] + b[axis]) * 0.5 - clo[axis]) / extent[axis] * BINS as f32) as usize).min(BINS - 1) < split
            };
            let mut l = 0;
            for j in 0..order.len() {
                if key(&order[j]) {
                    order.swap(l, j);
                    l += 1;
                }
            }
            l
        }
    } else {
        return me;
    };
    let (left, right) = order.split_at_mut(mid);
    build(nodes, bounds, left, first, depth + 1);
    let r = build(nodes, bounds, right, first + mid, depth + 1);
    nodes[me].index = r as u32;
    nodes[me].count = 0;
    me
}

// --- GPU --------------------------------------------------------------------

/// The tracer and the denoiser, each after the colour helpers and tone maps they share.
const TRACE_WGSL: &str = concat!(include_str!("shaders/pt_display.wgsl"), include_str!("shaders/pathtrace.wgsl"));
const DENOISE_WGSL: &str = concat!(include_str!("shaders/pt_display.wgsl"), include_str!("shaders/denoise.wgsl"));

/// Frames one command buffer may hold (see `PathTracer::staging`).
pub const PARAM_SLOTS: u32 = 16;

/// Bytes per pixel of the accumulation buffers: radiance (vec4) and guides (2 × vec4).
const ACCUM_BYTES: u64 = 16;
const GUIDE_BYTES: u64 = 32;

/// The largest image the tracer renders at once, in pixels: its buffers must fit the GPU's storage
/// binding limit. Callers that show a bigger window trace at a smaller size and scale up.
pub fn max_pixels(device: &wgpu::Device) -> u64 {
    device.limits().max_storage_buffer_binding_size / GUIDE_BYTES
}

/// Does every scene buffer fit one storage binding (and one buffer) on this device?
/// `Err` names the first that does not, with its size and the limit, in MiB.
pub fn check_fits(buffers: &[(&str, u64)], binding_limit: u64, buffer_limit: u64) -> Result<(), String> {
    let limit = binding_limit.min(buffer_limit);
    for &(what, bytes) in buffers {
        if bytes > limit {
            let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
            return Err(format!(
                "the scene's {what} take {:.1} MiB, more than the {:.1} MiB this GPU can bind as one storage buffer",
                mib(bytes),
                mib(limit)
            ));
        }
    }
    Ok(())
}

/// The path tracer's GPU state for one scene and one image size.
#[derive(Debug)]
pub struct PathTracer {
    pipeline: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    /// [`PARAM_SLOTS`] frames' parameters, each copied into `params` right before its dispatch: a
    /// `write_buffer` straight into `params` would land before the whole command buffer runs, so every
    /// sample recorded into one encoder would see the last frame's parameters (and its random seed).
    staging: wgpu::Buffer,
    scene_buffers: [wgpu::Buffer; 4], // triangles, BVH, table, texels
    accum: wgpu::Buffer,
    guide: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    denoiser: Denoiser,
    size: (u32, u32),
    frame: u32,
    seed: u32,
    lights: u32,
    tri_count: u32,
    layout: [u32; 4],
    offsets2: [u32; 4],
    grid: (Vec3, Vec3, u32),
    pano: [[u32; 4]; 2],
    env: [[u32; 4]; 2],
    look: Look,
    pub output: wgpu::Texture,
}

fn pack6(f: [u32; 6], on: bool) -> [[u32; 4]; 2] {
    [[f[0], f[1], f[2], f[3]], [f[4], f[5], u32::from(on), 0]]
}

impl PathTracer {
    /// Build the tracer for `scene` seen from `eye` (LOD levels are picked there).
    ///
    /// Refuses, saying which buffer and by how much, a scene whose triangles, BVH, table or texels
    /// do not fit the device's storage binding limit (128 MiB on a default WebGPU device, about
    /// 930k triangles): bound anyway, it would be a validation error and a black picture.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        eye: Vec3,
        size: (u32, u32),
    ) -> Result<Self, String> {
        use wgpu::util::DeviceExt;
        let geo = Geometry::from_scene(scene, eye);
        for s in &geo.skipped {
            log::info!("truth mode: {s}");
        }
        let limits = device.limits();
        check_fits(
            &[
                ("triangles", std::mem::size_of_val(geo.tris.as_slice()) as u64),
                ("BVH", std::mem::size_of_val(geo.nodes.as_slice()) as u64),
                ("table", std::mem::size_of_val(geo.table.as_slice()) as u64),
                ("texels", std::mem::size_of_val(geo.texels.as_slice()) as u64),
            ],
            limits.max_storage_buffer_binding_size,
            limits.max_buffer_size,
        )?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pathtrace.wgsl"),
            source: wgpu::ShaderSource::Wgsl(TRACE_WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("path tracer"),
            layout: None,
            module: &module,
            entry_point: Some("trace"),
            compilation_options: Default::default(),
            cache: None,
        });
        let storage = |label, bytes: &[u8]| {
            let bytes: Vec<u8> = if bytes.is_empty() { vec![0; 256] } else { bytes.to_vec() };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: &bytes,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let scene_buffers = [
            storage("pt triangles", bytemuck::cast_slice(&geo.tris)),
            storage("pt bvh", bytemuck::cast_slice(&geo.nodes)),
            storage("pt table", bytemuck::cast_slice(&geo.table)),
            storage("pt texels", bytemuck::cast_slice(&geo.texels)),
        ];
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt params"),
            size: size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt params, per frame"),
            size: size_of::<Params>() as u64 * u64::from(PARAM_SLOTS),
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        log::info!(
            "truth mode: {} triangles, {} BVH nodes, {} lights, {} texels",
            geo.triangles(),
            geo.nodes(),
            geo.lights(),
            geo.texels()
        );
        let (accum, guide, output, bind_group) = Self::sized(device, &pipeline, &params, &scene_buffers, size);
        let denoiser = Denoiser::new(device, &accum, &guide, &output, size);
        let _ = queue;
        Ok(Self {
            pipeline,
            params,
            staging,
            scene_buffers,
            accum,
            guide,
            bind_group,
            denoiser,
            size,
            frame: 0,
            seed: 0,
            lights: geo.light_count,
            tri_count: geo.triangles() as u32,
            layout: [geo.lights_at, geo.textures_at, geo.look.sky_count, geo.look.ground_count],
            offsets2: [geo.extras_at, geo.cells_at, geo.entries_at, 0],
            grid: geo.grid,
            pano: pack6(geo.pano, false),
            env: pack6(geo.env.unwrap_or_default(), geo.env.is_some()),
            look: geo.look,
            output,
        })
    }

    fn sized(
        device: &wgpu::Device,
        pipeline: &wgpu::ComputePipeline,
        params: &wgpu::Buffer,
        scene: &[wgpu::Buffer; 4],
        size: (u32, u32),
    ) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Texture, wgpu::BindGroup) {
        let pixels = u64::from(size.0.max(1) * size.1.max(1));
        let buffer = |label, bytes| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: pixels * bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let accum = buffer("pt accumulation", ACCUM_BYTES);
        let guide = buffer("pt guides", GUIDE_BYTES);
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pt output"),
            size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = output.create_view(&Default::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("path tracer"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: scene[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: scene[1].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: scene[2].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: scene[3].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: accum.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: guide.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&view) },
            ],
        });
        (accum, guide, output, bind_group)
    }

    /// The image size.
    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Render at another size (the window changed). Starts over.
    pub fn resize(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if size == self.size {
            return;
        }
        let (accum, guide, output, bind_group) =
            Self::sized(device, &self.pipeline, &self.params, &self.scene_buffers, size);
        self.denoiser = Denoiser::new(device, &accum, &guide, &output, size);
        (self.accum, self.guide, self.output, self.bind_group) = (accum, guide, output, bind_group);
        self.size = size;
        self.frame = 0;
    }

    /// Samples per pixel so far.
    pub fn samples(&self) -> u32 {
        self.frame
    }

    /// Start over (the camera moved). The first sample of the next frame overwrites the sums.
    pub fn reset(&mut self) {
        self.frame = 0;
        self.seed = self.seed.wrapping_add(0x9e37_79b9);
    }

    /// Add one sample per pixel and refresh `output` (the plain running mean, tone mapped). At most
    /// [`PARAM_SLOTS`] calls per command buffer.
    pub fn record(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &OrbitCamera,
        o: &TruthOptions,
    ) {
        let aspect = self.size.0 as f32 / self.size.1.max(1) as f32;
        let view_proj: Mat4 = camera.projection(aspect) * camera.view();
        let l = &self.look;
        let (fog_color, fog_range, fog_exp) = l.fog.unwrap_or((Vec3::ZERO, 0.0, false));
        let p = Params {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            eye: camera.eye().extend(f32::from(u8::from(camera.ortho.is_some()))).to_array(),
            forward: camera.forward().extend(f32::from(u8::from(o.headlight))).to_array(),
            dims: [self.size.0, self.size.1, self.frame, self.lights],
            opts: [o.bounces.clamp(1, 32), o.tone_map as u32, self.tri_count, self.seed],
            layout: self.layout,
            pano: self.pano,
            env: self.env,
            env_color: l.env_color.extend(0.0).to_array(),
            env_rot: l.env_rot.to_cols_array_2d(),
            look: [o.exposure, fog_range, f32::from(u8::from(fog_exp)), 0.0],
            fog_color: fog_color.extend(1.0).to_array(),
            sky: l.sky,
            ground: l.ground,
            clips: l.clips,
            grid_lo: self.grid.0.extend(self.grid.2 as f32).to_array(),
            grid_hi: self.grid.1.extend(0.0).to_array(),
            offsets2: self.offsets2,
            local_fogs: l.local_fogs,
        };
        let bytes = size_of::<Params>() as u64;
        let slot = u64::from(self.frame % PARAM_SLOTS) * bytes;
        queue.write_buffer(&self.staging, slot, bytemuck::bytes_of(&p));
        encoder.copy_buffer_to_buffer(&self.staging, slot, &self.params, 0, bytes);
        let mut pass = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("path trace"), timestamp_writes: None });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.size.0.div_ceil(8), self.size.1.div_ceil(8), 1);
        self.frame += 1;
    }

    /// Show the running mean in `output` again without adding a sample (after the denoiser wrote it).
    pub fn record_display(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, o: &TruthOptions) {
        self.denoiser.show(queue, encoder, self.size, self.frame, o);
    }

    /// Denoise the running mean into `output` (after [`PathTracer::record`]).
    pub fn denoise(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, o: &TruthOptions) {
        self.denoiser.record(queue, encoder, self.size, self.frame, o);
    }
}

// --- denoiser ------------------------------------------------------------------

/// À-trous passes: 5 give a 61-pixel footprint (steps 1, 2, 4, 8, 16).
const ATROUS_PASSES: u32 = 5;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DenoiseParams {
    /// width, height, step, samples
    dims: [u32; 4],
    /// exposure, tone map, 0, 0
    look: [f32; 4],
}

/// The edge-avoiding à-trous filter (see the module notes). Ping-pongs between two buffers.
#[derive(Debug)]
pub struct Denoiser {
    demod: wgpu::ComputePipeline,
    atrous: wgpu::ComputePipeline,
    remod: wgpu::ComputePipeline,
    show: wgpu::ComputePipeline,
    /// One uniform and bind group per pass: demodulate, the à-trous passes, remodulate.
    uniforms: Vec<wgpu::Buffer>,
    groups: Vec<wgpu::BindGroup>,
}

impl Denoiser {
    fn new(
        device: &wgpu::Device,
        accum: &wgpu::Buffer,
        guide: &wgpu::Buffer,
        output: &wgpu::Texture,
        size: (u32, u32),
    ) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("denoise.wgsl"),
            source: wgpu::ShaderSource::Wgsl(DENOISE_WGSL.into()),
        });
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("denoise"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("denoise"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipe = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pixels = u64::from(size.0.max(1) * size.1.max(1));
        let ping = [0, 1].map(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("denoise ping-pong"),
                size: pixels * 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        });
        let view = output.create_view(&Default::default());
        let passes = ATROUS_PASSES as usize + 2;
        let mut uniforms = Vec::with_capacity(passes);
        let mut groups = Vec::with_capacity(passes);
        for i in 0..passes {
            // Pass 0 writes ping[0]; à-trous pass k reads ping[k % 2] and writes the other; the last reads
            // what the final à-trous pass wrote (and writes only the texture).
            let src = if i == 0 { 1 } else { (i - 1) % 2 };
            let u = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("denoise params"),
                size: size_of::<DenoiseParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("denoise"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: accum.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: guide.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: ping[src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: ping[1 - src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&view) },
                ],
            }));
            uniforms.push(u);
        }
        Self {
            demod: pipe("demodulate"),
            atrous: pipe("atrous"),
            remod: pipe("remodulate"),
            show: pipe("show_mean"),
            uniforms,
            groups,
        }
    }

    /// Write the plain running mean into the output again (pass 0's uniform and bind group serve).
    fn show(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        spp: u32,
        o: &TruthOptions,
    ) {
        let look = [o.exposure, o.tone_map as u32 as f32, 0.0, 0.0];
        queue.write_buffer(
            &self.uniforms[0],
            0,
            bytemuck::bytes_of(&DenoiseParams { dims: [size.0, size.1, 0, spp], look }),
        );
        let mut pass = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("show mean"), timestamp_writes: None });
        pass.set_pipeline(&self.show);
        pass.set_bind_group(0, &self.groups[0], &[]);
        pass.dispatch_workgroups(size.0.div_ceil(8), size.1.div_ceil(8), 1);
    }

    fn record(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        spp: u32,
        o: &TruthOptions,
    ) {
        let look = [o.exposure, o.tone_map as u32 as f32, 0.0, 0.0];
        let last = self.uniforms.len() - 1;
        for (i, u) in self.uniforms.iter().enumerate() {
            let step = if i == 0 || i == last { 0 } else { 1u32 << (i - 1) };
            queue.write_buffer(u, 0, bytemuck::bytes_of(&DenoiseParams { dims: [size.0, size.1, step, spp], look }));
        }
        let mut pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("denoise"), timestamp_writes: None });
        let groups = (size.0.div_ceil(8), size.1.div_ceil(8), 1);
        for (i, g) in self.groups.iter().enumerate() {
            pass.set_pipeline(if i == 0 {
                &self.demod
            } else if i == last {
                &self.remod
            } else {
                &self.atrous
            });
            pass.set_bind_group(0, g, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
    }
}

// --- showing it -----------------------------------------------------------------

const BLIT_WGSL: &str = r"
@group(0) @binding(0) var img: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
    let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    var o: V;
    o.pos = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    o.uv = uv;
    return o;
}
// The tracer's output is display-encoded: as is for a plain target, decoded for an sRGB one.
@fragment fn fs_plain(v: V) -> @location(0) vec4f { return vec4f(textureSample(img, smp, v.uv).rgb, 1.0); }
@fragment fn fs_srgb(v: V) -> @location(0) vec4f {
    let c = textureSample(img, smp, v.uv).rgb;
    return vec4f(select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)), 1.0);
}
";

/// Draws the tracer's output over a whole target (a window), scaled to fit.
#[derive(Debug)]
pub struct Blit {
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

impl Blit {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("truth blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("truth blit"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if format.is_srgb() { "fs_srgb" } else { "fs_plain" }),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("truth blit"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self { pipeline, sampler }
    }

    pub fn draw(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        source: &wgpu::Texture,
    ) {
        let view = source.create_view(&Default::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("truth blit"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("truth blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// The largest picture the live view traces: a bigger window is traced smaller and scaled up.
pub const LIVE_MAX_PIXELS: u64 = 1 << 20;

/// The size the live view traces a `window`-sized picture at.
pub fn live_size(device: &wgpu::Device, window: (u32, u32)) -> (u32, u32) {
    let max = max_pixels(device).min(LIVE_MAX_PIXELS) as f64;
    let px = f64::from(window.0.max(1)) * f64::from(window.1.max(1));
    let s = if px > max { (max / px).sqrt() } else { 1.0 };
    (((f64::from(window.0) * s) as u32).max(1), ((f64::from(window.1) * s) as u32).max(1))
}

/// Render `o.spp` samples per pixel of `scene` from `camera` into an image (blocking).
pub fn render(
    gpu: &crate::Gpu,
    scene: &Scene,
    camera: &OrbitCamera,
    size: (u32, u32),
    o: &TruthOptions,
) -> Result<image::RgbaImage, crate::headless::ReadbackError> {
    let mut pt = PathTracer::new(&gpu.device, &gpu.queue, scene, camera.eye(), size)
        .map_err(crate::headless::ReadbackError::Refused)?;
    // A few samples per submission keeps each command buffer short (drivers time out long ones).
    let mut left = o.spp.max(1);
    while left > 0 {
        let n = left.min(8);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        for _ in 0..n {
            pt.record(&gpu.queue, &mut encoder, camera, o);
        }
        left -= n;
        if left == 0 && o.denoise {
            pt.denoise(&gpu.queue, &mut encoder, o);
        }
        gpu.queue.submit([encoder.finish()]);
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    }
    crate::headless::read_texture(gpu, &pt.output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scene_too_big_for_one_storage_binding_is_refused_by_name() {
        let mib = 1024 * 1024;
        assert!(check_fits(&[("triangles", 100 * mib), ("BVH", 10 * mib)], 128 * mib, 256 * mib).is_ok());
        let why = check_fits(&[("triangles", 10 * mib), ("BVH", 130 * mib)], 128 * mib, 256 * mib).unwrap_err();
        assert!(why.contains("BVH") && why.contains("130.0 MiB") && why.contains("128.0 MiB"), "{why}");
        // The smaller of the two limits counts.
        assert!(check_fits(&[("texels", 70 * mib)], 128 * mib, 64 * mib).is_err());
        // About 930k triangles fill a default WebGPU binding (144 bytes each).
        let tri = std::mem::size_of::<GpuTri>() as u64;
        assert_eq!(tri, 144);
        assert!(check_fits(&[("triangles", 940_000 * tri)], 128 * mib, 256 * mib).is_err());
    }

    fn tri(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> GpuTri {
        GpuTri { v: [a, b, c].map(|p| [p[0], p[1], p[2], 0.0]), n: [[0.0, 0.0, 1.0, 0.0]; 3], t: [[0.0; 4]; 3] }
    }

    fn validate(src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn the_shaders_parse_and_validate() {
        validate(TRACE_WGSL);
        validate(DENOISE_WGSL);
    }

    #[test]
    fn rust_and_wgsl_agree_on_the_struct_sizes() {
        let span = |src: &str, name: &str| {
            let m = naga::front::wgsl::parse_str(src).unwrap();
            m.types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some(name))
                .map(|(_, t)| match t.inner {
                    naga::TypeInner::Struct { span, .. } => span as usize,
                    _ => 0,
                })
                .unwrap()
        };
        assert_eq!(size_of::<Params>(), span(TRACE_WGSL, "Params"));
        assert_eq!(size_of::<GpuTri>(), span(TRACE_WGSL, "Tri"));
        assert_eq!(size_of::<GpuNode>(), span(TRACE_WGSL, "Node"));
        assert_eq!(size_of::<DenoiseParams>(), span(DENOISE_WGSL, "D"));
    }

    #[test]
    fn the_bvh_holds_every_triangle_once_inside_its_bounds() {
        let mut tris: Vec<GpuTri> = (0..1000)
            .map(|i| {
                let x = (i % 10) as f32;
                let y = ((i / 10) % 10) as f32;
                let z = (i / 100) as f32;
                tri([x, y, z], [x + 0.5, y, z], [x, y + 0.5, z + 0.2])
            })
            .collect();
        let nodes = build_bvh(&mut tris);
        let mut seen = vec![0u32; tris.len()];
        let mut stack = vec![0usize];
        while let Some(n) = stack.pop() {
            let node = nodes[n];
            if node.count > 0 {
                for t in node.index..node.index + node.count {
                    seen[t as usize] += 1;
                    let (a, b) = tri_bounds(&tris[t as usize]);
                    assert!(a.cmpge(Vec3::from(node.min) - 1e-5).all() && b.cmple(Vec3::from(node.max) + 1e-5).all());
                }
            } else {
                stack.push(n + 1);
                stack.push(node.index as usize);
            }
        }
        assert!(seen.iter().all(|&s| s == 1), "every triangle in exactly one leaf");
        assert!(nodes.len() < tris.len(), "leaves hold several triangles: {} nodes", nodes.len());
    }

    #[test]
    fn a_degenerate_heap_of_triangles_stays_inside_the_stack_depth() {
        // Every centroid on one line, spaced so SAH keeps splitting one off: depth must stop at MAX_DEPTH.
        let mut tris: Vec<GpuTri> = (0..5000)
            .map(|i| (i as f32).powi(3))
            .map(|x| tri([x, 0.0, 0.0], [x + 0.1, 0.0, 0.0], [x, 0.1, 0.0]))
            .collect();
        let nodes = build_bvh(&mut tris);
        fn depth(nodes: &[GpuNode], n: usize) -> u32 {
            let node = nodes[n];
            if node.count > 0 { 0 } else { 1 + depth(nodes, n + 1).max(depth(nodes, node.index as usize)) }
        }
        assert!(depth(&nodes, 0) <= MAX_DEPTH, "depth {}", depth(&nodes, 0));
    }

    fn geo(xml: &str) -> Geometry {
        let mut scene = x3d_scene::parse_str(xml).unwrap();
        scene.advance(0.0);
        Geometry::from_scene(&scene, Vec3::new(0.0, 0.0, 10.0))
    }

    #[test]
    fn scoped_lights_reach_only_their_group() {
        let g = geo(r#"<X3D><Scene>
              <Group><PointLight global="false" location="0 1 0"/><Shape><Box/></Shape></Group>
              <Shape><Sphere/></Shape>
              <DirectionalLight/>
            </Scene></X3D>"#);
        assert_eq!(g.lights(), 2);
        let light_bit = |i: usize| g.table[g.lights_at as usize + i * LIGHT_ROWS + 4][0].to_bits();
        let mat_mask = |m: usize| g.table[m * MAT_ROWS + 6][2].to_bits();
        let (scoped, global) =
            if light_bit(0) == light_bit(1) { panic!("one key") } else { (light_bit(0), light_bit(1)) };
        // Material 0 is the box inside the group, 1 the sphere outside it.
        assert_ne!(mat_mask(0) & scoped, 0, "the box is lit by its group's light");
        assert_ne!(mat_mask(0) & global, 0);
        assert_eq!(mat_mask(1) & scoped, 0, "the sphere is not");
        assert_ne!(mat_mask(1) & global, 0);
    }

    #[test]
    fn the_light_grid_lists_every_light_that_reaches_a_cell() {
        let mut xml = String::from("<X3D><Scene><Shape><Box size='40 1 40'/></Shape><DirectionalLight/>");
        for i in 0..100 {
            let (x, z) = ((i % 10) as f32 * 4.0 - 18.0, (i / 10) as f32 * 4.0 - 18.0);
            xml += &format!("<PointLight location='{x} 1 {z}' radius='3'/>");
        }
        xml += "</Scene></X3D>";
        let mut scene = x3d_scene::parse_str(&xml).unwrap();
        scene.advance(0.0);
        let lights: Vec<&x3d_scene::Light> = scene.lights.iter().collect();
        let grid = LightGrid::build(&lights, (Vec3::new(-20.0, -0.5, -20.0), Vec3::new(20.0, 0.5, 20.0)));
        assert!(grid.n >= 2);
        let global = grid.cells.last().unwrap();
        assert_eq!(global[1], 1, "only the directional light is global");
        // Every point on the floor: every light within reach is in its cell's list or the global one.
        let size = (grid.hi - grid.lo) / grid.n as f32;
        for k in 0..2000 {
            let p = Vec3::new((k % 50) as f32 * 0.79 - 19.5, 0.5, (k / 50) as f32 * 0.99 - 19.5);
            let c = ((p - grid.lo) / size).floor().as_uvec3();
            let [start, count] = grid.cells[((c.z * grid.n + c.y) * grid.n + c.x) as usize];
            let listed: Vec<u32> = grid.entries[start as usize..(start + count) as usize].iter().map(|e| e.0).collect();
            for (i, l) in lights.iter().enumerate() {
                if let LightKind::Point { location, radius, .. } = l.kind {
                    if location.distance(p) <= radius {
                        assert!(listed.contains(&(i as u32)), "light {i} reaches {p} but its cell does not list it");
                    }
                }
            }
            let last = grid.entries[(start + count).max(1) as usize - 1].1;
            assert!(count == 0 || (last - 1.0).abs() < 1e-4, "the CDF ends at 1");
        }
        // Sparse: far fewer entries than lights × cells.
        assert!(grid.entries.len() < 100 * grid.cells.len() / 4, "{} entries", grid.entries.len());
    }

    #[test]
    fn switches_and_lods_keep_only_what_is_shown() {
        let g = geo(r#"<X3D><Scene>
              <Switch whichChoice="1"><Shape><Box/></Shape><Shape><Sphere/></Shape></Switch>
              <LOD range="5"><Shape><Cone/></Shape><Shape><Box size="0.1 0.1 0.1"/></Shape></LOD>
            </Scene></X3D>"#);
        // The sphere (not the first box) and, 10 m away, the far LOD level (a 12-triangle box).
        let sphere = geo(r#"<X3D><Scene><Shape><Sphere/></Shape></Scene></X3D>"#).triangles();
        assert_eq!(g.triangles(), sphere + 12, "sphere + far box");
    }

    #[test]
    fn transparent_and_clipped_draws_are_tested_during_traversal() {
        let g = geo(r#"<X3D><Scene>
              <Shape><Appearance><Material transparency="0.5"/></Appearance><Box/></Shape>
              <Shape><Box/></Shape>
            </Scene></X3D>"#);
        let flags = |t: &GpuTri| t.v[1][3].to_bits();
        let mats = |t: &GpuTri| t.v[0][3].to_bits();
        assert!(g.tris.iter().filter(|t| mats(t) == 0).all(|t| flags(t) & TRI_TEST != 0));
        assert!(g.tris.iter().filter(|t| mats(t) == 1).all(|t| flags(t) & TRI_TEST == 0));
    }
}
