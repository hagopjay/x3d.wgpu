//! The *output* of loading: a flat, GPU-friendly description of a scene.
//!
//! X3D is a tree (Transforms inside Groups inside Switches…). Renderers
//! prefer flat lists. Loading walks the tree once and produces:
//!
//! - [`Mesh`]es — unique vertex/index data. A geometry that is `DEF`'d once
//!   and `USE`'d ten times becomes **one** mesh (shared through `Arc`).
//! - [`Draw`]s — "draw mesh *m* with this world matrix and this material".
//! - [`Light`]s, [`Viewpoint`]s and the [`Background`], already in world space.

use std::path::PathBuf;
use std::sync::Arc;

use glam::{Mat4, Quat, Vec3, Vec4};

use crate::report::Report;
use crate::runtime::{Animation, Offsets, TransformNode, Value};

/// One vertex as the GPU sees it.
///
/// 🦀 `#[repr(C)]` fixes the field order and padding so the bytes match the
/// vertex layout declared in the renderer. With the `bytemuck` feature the
/// type is also `Pod` ("plain old data"), so a `&[Vertex]` can be viewed as
/// `&[u8]` for free and copied straight into a GPU buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// RGBA from a Color/ColorRGBA node, or white.
    pub color: [f32; 4],
    /// Texture coordinate: (s, t, 0) from a TextureCoordinate, or the
    /// object-space position for `TextureCoordinateGenerator mode='COORD'`.
    /// The material's texture matrix turns it into the final (s, t).
    pub texcoord: [f32; 3],
}

// 🦀 A compile-time check: if someone adds a field, this stops the build
// until the GPU vertex layout is updated too.
const _: () = assert!(std::mem::size_of::<Vertex>() == 52);

/// A second, optional vertex stream: what only some meshes carry. One per vertex of [`Mesh::vertices`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct ExtraVertex {
    /// X3D 4.1 `Tangent` (xyz, w = ±1 handedness); all zero when the geometry has none.
    pub tangent: [f32; 4],
    /// MultiTextureCoordinate's second, third and fourth sets (the first is `Vertex::texcoord`).
    pub sets: [[f32; 3]; 3],
}

const _: () = assert!(std::mem::size_of::<ExtraVertex>() == 52);

/// How many texture coordinate sets a mesh carries at most (`Vertex::texcoord` and three in [`ExtraVertex`]).
pub const MAX_TEXCOORD_SETS: usize = 4;

/// What kind of primitives a mesh's indices describe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Topology {
    Triangles,
    Lines,
    Points,
}

/// An axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    /// The "nothing" box: `min = +∞`, `max = −∞`, so any union replaces it.
    pub const EMPTY: Self = Self { min: Vec3::INFINITY, max: Vec3::NEG_INFINITY };

    pub fn is_empty(&self) -> bool {
        self.min.cmpgt(self.max).any()
    }
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }
    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }
    pub fn union(self, other: Self) -> Self {
        Self { min: self.min.min(other.min), max: self.max.max(other.max) }
    }
    /// The box around this box after a transform (all 8 corners).
    pub fn transformed(&self, m: &Mat4) -> Self {
        if self.is_empty() {
            return *self;
        }
        let (lo, hi) = (self.min, self.max);
        (0..8)
            .map(|i| {
                let corner = Vec3::new(
                    if i & 1 == 0 { lo.x } else { hi.x },
                    if i & 2 == 0 { lo.y } else { hi.y },
                    if i & 4 == 0 { lo.z } else { hi.z },
                );
                m.transform_point3(corner)
            })
            .collect()
    }
}

/// 🦀 Implementing `FromIterator` lets you write `points.iter().collect::<Aabb>()`.
impl FromIterator<Vec3> for Aabb {
    fn from_iter<I: IntoIterator<Item = Vec3>>(iter: I) -> Self {
        iter.into_iter().fold(Self::EMPTY, |b, p| Self { min: b.min.min(p), max: b.max.max(p) })
    }
}

/// CPU-side geometry, ready to upload.
#[derive(Debug, Clone)]
pub struct Mesh {
    pub topology: Topology,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// `solid='true'`: back faces may be culled.
    pub solid: bool,
    /// The geometry carried its own colours (Color/ColorRGBA).
    pub has_colors: bool,
    /// Its colours came from a ColorRGBA node: X_ITE then draws the shape
    /// blended (as transparent), whatever the material says.
    pub rgba_colors: bool,
    /// A FogCoordinate gave each vertex its fog depth (0 clear … 1 all fog), held in `texcoord[2]`
    /// in place of a distance from the eye.
    pub fog_coords: bool,
    /// TextureCoordinateGenerator modes other than COORD (which is baked into `texcoord`): the vertex shader
    /// makes each vertex's texture coordinate from its position and normal.
    pub texgen: Option<TexGen>,
    /// Per-vertex tangents and texture coordinate sets past the first; empty when the geometry has neither.
    pub extra: Vec<ExtraVertex>,
    /// How many texture coordinate sets the geometry gave (1 to [`MAX_TEXCOORD_SETS`]; MultiTexture stage
    /// *i* reads set min(i, sets − 1)), and the generator modes of sets 2 to 4, if any.
    pub texcoord_sets: u8,
    pub set_texgen: [Option<TexGenMode>; 3],
    /// Tangents are in `extra`.
    pub has_tangents: bool,
    pub bounds: Aabb,
    /// For logs: the X3D node name and DEF, e.g. `IndexedFaceSet "Hull"`.
    pub label: String,
    /// Named per-vertex data for ComposedShaders: the geometry's FloatVertexAttribute,
    /// Matrix3VertexAttribute and Matrix4VertexAttribute, one entry per vertex of `vertices`.
    pub attributes: Vec<VertexAttribute>,
}

/// A `TextureCoordinateGenerator` mode the GPU evaluates per vertex (19775-1 18.4.8, Table 18.6), with its
/// `parameter` values. Eye-space modes use the camera's view; the texture matrix applies after, as to any
/// texture coordinate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TexGen {
    pub mode: TexGenMode,
    pub parameter: [f32; 6],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum TexGenMode {
    /// Sphere map from the eye-space normal: (n.x, n.y) / 2 + 0.5.
    Sphere = 1,
    CameraSpaceNormal = 2,
    CameraSpacePosition = 3,
    CameraSpaceReflectionVector = 4,
    /// Sphere map from the local normal.
    SphereLocal = 5,
    CoordEye = 7,
    /// Perlin noise of the local position × parameter[0..3] + parameter[3..6].
    Noise = 8,
    /// The same on the eye-space position.
    NoiseEye = 9,
    /// The eye ray refracted through the eye-space normal, index parameter[0].
    SphereReflect = 10,
    /// The ray from parameter[1..4] (a local point) refracted through the local normal, index parameter[0].
    SphereReflectLocal = 11,
}

impl TexGenMode {
    /// X3D's mode names; `COORD` is not here, being baked into the vertices.
    pub fn parse(mode: &str) -> Option<Self> {
        Some(match mode {
            "SPHERE" => Self::Sphere,
            "CAMERASPACENORMAL" => Self::CameraSpaceNormal,
            "CAMERASPACEPOSITION" => Self::CameraSpacePosition,
            "CAMERASPACEREFLECTIONVECTOR" => Self::CameraSpaceReflectionVector,
            "SPHERE-LOCAL" => Self::SphereLocal,
            "COORD-EYE" => Self::CoordEye,
            "NOISE" => Self::Noise,
            "NOISE-EYE" => Self::NoiseEye,
            "SPHERE-REFLECT" => Self::SphereReflect,
            "SPHERE-REFLECT-LOCAL" => Self::SphereReflectLocal,
            _ => return None,
        })
    }
}

/// One named per-vertex input (X3D's `attrib` field): `components` floats for each vertex, so `values` is
/// `components × vertices` long. A Matrix3VertexAttribute has 9 (three columns of 3), a Matrix4VertexAttribute 16.
#[derive(Debug, Clone, PartialEq)]
pub struct VertexAttribute {
    pub name: String,
    pub components: u32,
    pub values: Vec<f32>,
}

impl Mesh {
    pub fn new(topology: Topology, vertices: Vec<Vertex>, indices: Vec<u32>) -> Self {
        let bounds = vertices.iter().map(|v| Vec3::from(v.position)).collect();
        Self {
            topology,
            vertices,
            indices,
            solid: true,
            has_colors: false,
            rgba_colors: false,
            fog_coords: false,
            texgen: None,
            extra: Vec::new(),
            texcoord_sets: 1,
            set_texgen: [None; 3],
            has_tangents: false,
            bounds,
            label: String::new(),
            attributes: Vec::new(),
        }
    }

    /// Number of primitives (triangles, line segments or points).
    pub fn primitive_count(&self) -> usize {
        match self.topology {
            Topology::Triangles => self.indices.len() / 3,
            Topology::Lines => self.indices.len() / 2,
            Topology::Points => self.indices.len(),
        }
    }

    /// Merge identical vertices (same position, normal and colour).
    ///
    /// 🦀 `f32` is not `Hash`/`Eq` (NaN ≠ NaN), so we hash the *bit
    /// patterns* instead. `to_bits` turns each float into a `u32`.
    pub fn weld(&mut self) {
        use std::collections::HashMap;
        let key = |v: &Vertex| -> [u32; 13] {
            let mut k = [0u32; 13];
            let all = v.position.iter().chain(&v.normal).chain(&v.color).chain(&v.texcoord);
            for (slot, f) in k.iter_mut().zip(all) {
                *slot = f.to_bits();
            }
            k
        };
        let mut seen: HashMap<[u32; 13], u32> = HashMap::with_capacity(self.vertices.len());
        let mut unique = Vec::with_capacity(self.vertices.len());
        let remap: Vec<u32> = self
            .vertices
            .iter()
            .map(|v| {
                // 🦀 The entry API: look up once, insert if missing.
                *seen.entry(key(v)).or_insert_with(|| {
                    unique.push(*v);
                    (unique.len() - 1) as u32
                })
            })
            .collect();
        for i in &mut self.indices {
            *i = remap[*i as usize];
        }
        self.vertices = unique;
    }
}

/// An image used as a texture: a file resolved on disk, or the bytes of a
/// `data:` url (then `path` is just a label, `data:<hash>`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TextureRef {
    pub path: PathBuf,
    pub repeat_s: bool,
    pub repeat_t: bool,
    /// A repeated picture is mirrored every other time (TextureProperties MIRRORED_REPEAT), along s and t.
    pub mirror: [bool; 2],
    /// Decoded `data:` url bytes (PNG/JPEG), when the image is inline.
    pub inline: Option<std::sync::Arc<[u8]>>,
    /// Sample with the nearest texel when magnified (a `PixelTexture`: X_ITE draws its pixels as sharp blocks).
    pub nearest: bool,
}

/// Six images, one per cube face (X3D `ComposedCubeMapTexture`), in the
/// order +X (right), −X (left), +Y (top), −Y (bottom), +Z (front... see below).
///
/// X3D names the faces from a viewer looking down −Z: `front` is −Z,
/// `back` +Z, `left` −X, `right` +X, `top` +Y, `bottom` −Y.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeMap {
    /// +X, −X, +Y, −Y, +Z, −Z (the GPU's cube-face order).
    pub faces: [TextureRef; 6],
}

/// X3D 4 `EnvironmentLight`: light from all around, given as cube maps
/// (image-based lighting). Only physically based materials receive it.
#[derive(Debug, Clone, PartialEq)]
pub struct Environment {
    pub color: Vec3,
    pub intensity: f32,
    pub on: bool,
    /// Rotates the environment (applied to lookup directions).
    pub rotation: glam::Quat,
    /// For diffuse light (irradiance). If missing, `specular` is used.
    pub diffuse: Option<CubeMap>,
    /// For reflections (prefiltered by roughness). If missing, `diffuse`.
    pub specular: Option<CubeMap>,
}

/// The texture slots of X3D 4 materials. `None` = no texture in that slot.
///
/// | slot | Material | PhysicalMaterial | UnlitMaterial |
/// |---|---|---|---|
/// | `base` | diffuseTexture, or Appearance.texture | baseTexture | emissiveTexture, or Appearance.texture |
/// | `normal` | normalTexture | normalTexture | – |
/// | `metallic_roughness` | – | metallicRoughnessTexture (G = roughness, B = metallic) | – |
/// | `occlusion` | occlusionTexture | occlusionTexture (R) | – |
/// | `emissive` | emissiveTexture | emissiveTexture | – |
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct Textures {
    pub base: Option<TextureRef>,
    pub normal: Option<TextureRef>,
    pub metallic_roughness: Option<TextureRef>,
    pub occlusion: Option<TextureRef>,
    pub emissive: Option<TextureRef>,
    /// A cube map texture (Appearance.texture, or a MultiTexture stage): the surface shows it along the
    /// reflected view direction, multiplied into the base colour (or added, `reflect_add`).
    pub reflection: Option<Reflection>,
    /// The cube map's MultiTexture stage was ADD (or a kin of it): its colour is added, not multiplied.
    pub reflect_add: bool,
    /// A 3D texture (PixelTexture3D, ComposedTexture3D, ImageTexture3D) in Appearance.texture: it takes the
    /// base slot's place, sampled at (s, t, r) after the texture matrix.
    pub volume: Option<Volume3D>,
    /// A MultiTexture whose stages the shader combines (19775-1 18.4.3), each through its own coordinates and
    /// transform; `base` is then empty.
    pub multi: Option<Multi>,
}

/// One MultiTexture stage as drawn: its texture, how it combines, and its texture transform.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiStage {
    pub texture: TextureRef,
    pub stage: crate::multitex::Stage,
    pub matrix: Mat4,
}

/// A MultiTexture's stages and its `color` and `alpha` (the FACTOR). Shared by pointer, like [`Volume3D`].
#[derive(Debug, Clone, PartialEq)]
pub struct MultiTextures {
    pub stages: Vec<MultiStage>,
    pub factor: glam::Vec4,
}

/// How many MultiTexture stages the shader combines.
pub const MAX_STAGES: usize = 8;

#[derive(Debug, Clone)]
pub struct Multi(pub Arc<MultiTextures>);

impl PartialEq for Multi {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Multi {}

impl std::hash::Hash for Multi {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        Arc::as_ptr(&self.0).hash(h);
    }
}

/// A 3D texture a surface shows, shared by every material that uses it (DEF/USE). Two are equal when they are
/// the same upload: compared and hashed by pointer, not by voxels.
#[derive(Debug, Clone)]
pub struct Volume3D(pub Arc<crate::texture3d::Texture3D>);

impl PartialEq for Volume3D {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for Volume3D {}
impl std::hash::Hash for Volume3D {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        Arc::as_ptr(&self.0).hash(h);
    }
}

/// What a surface reflects.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Reflection {
    /// ComposedCubeMapTexture's six images, or an ImageCubeMapTexture's one image cut into six at load.
    Faces(Box<CubeMap>),
    /// A cube of the Background alone (sky, ground and panorama): what a renderer that cannot draw a
    /// [`Reflection::Generated`] cube shows instead, and what one shows before its first update.
    Background,
    /// GeneratedCubeMapTexture: the scene around the shape, rendered into six faces from the shape's
    /// centre (see [`GeneratedCube`]).
    Generated(GeneratedCube),
}

/// A GeneratedCubeMapTexture (19775-1 34.4.4): the renderer draws the scene into its six faces from
/// the centre of the shapes that use it, leaving those shapes out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GeneratedCube {
    /// Tells the cubes of one load apart (DEF / USE share one).
    pub id: u32,
    /// Texels across each face (`size`, rounded to a power of two, 8 to 1024).
    pub size: u32,
    pub update: CubeUpdate,
}

/// A RenderedTexture (X3D 4.1, 19775-1 18.4.8): the scene seen from a viewpoint, drawn into a 2D texture
/// that surfaces show like any image (its [`TextureRef::path`] is `rendered:<id>`, see
/// [`TextureRef::rendered_id`]).
#[derive(Debug, Clone, PartialEq)]
pub struct RenderedTexture {
    /// Tells the textures of one load apart (DEF / USE share one); shared with [`GeneratedCube::id`]'s counter.
    pub id: u32,
    /// Texels across and up (`dimensions` 0 and 1, 1 to [`RenderedTexture::MAX_SIZE`]).
    pub width: u32,
    pub height: u32,
    /// Same values as a GeneratedCubeMapTexture's.
    pub update: CubeUpdate,
    /// The camera: the `viewpoint` field, where that Viewpoint sits in the world (the default
    /// Viewpoint when the field is empty).
    pub viewpoint: Viewpoint,
    /// `excludeNodes`: the draws (indices into [`Scene::draws`]) left out of the picture. Draws that
    /// show the texture itself are always left out (a picture cannot contain itself).
    pub exclude: Vec<u32>,
}

impl RenderedTexture {
    /// The largest `dimensions` accepted (a file must not ask for a gigabyte target).
    pub const MAX_SIZE: u32 = 2048;
    /// The path of its [`TextureRef`].
    pub fn path(id: u32) -> PathBuf {
        PathBuf::from(format!("rendered:{id}"))
    }
}

impl TextureRef {
    /// The [`RenderedTexture::id`] this texture shows, when it is one.
    pub fn rendered_id(&self) -> Option<u32> {
        self.inline.is_none().then_some(())?;
        self.path.to_str()?.strip_prefix("rendered:")?.parse().ok()
    }
}

/// GeneratedCubeMapTexture `update`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CubeUpdate {
    /// No updates after the first picture (taken when the scene is first drawn).
    #[default]
    None,
    /// One picture, on the next frame.
    NextFrameOnly,
    /// A new picture every frame.
    Always,
}

impl CubeUpdate {
    pub fn parse(s: &str) -> Self {
        match s {
            "ALWAYS" => Self::Always,
            "NEXT_FRAME_ONLY" => Self::NextFrameOnly,
            _ => Self::None,
        }
    }
}

impl Textures {
    pub const NONE: Self = Self {
        base: None,
        normal: None,
        metallic_roughness: None,
        occlusion: None,
        emissive: None,
        reflection: None,
        reflect_add: false,
        volume: None,
        multi: None,
    };

    /// The slots in a fixed order (matches the renderer's bind group).
    pub fn slots(&self) -> [Option<&TextureRef>; 5] {
        [&self.base, &self.normal, &self.metallic_roughness, &self.occlusion, &self.emissive].map(Option::as_ref)
    }
    pub fn is_empty(&self) -> bool {
        self.slots().iter().all(Option::is_none) && self.reflection.is_none() && self.volume.is_none()
    }
}

/// PhysicalMaterial's metallic-roughness parameters, and the glTF material extensions layered on them
/// (`KHR_materials_ior`, `_specular`, `_clearcoat`, `_sheen`; see [`crate::parse`] for how a scene sets them).
/// The defaults are glTF's: with them the surface is plain metallic-roughness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pbr {
    pub metallic: f32,
    pub roughness: f32,
    pub occlusion_strength: f32,
    pub normal_scale: f32,
    /// Index of refraction of the dielectric part (1.5: F0 = 0.04).
    pub ior: f32,
    /// KHR_materials_specular: how strong the dielectric reflection is (`specularFactor`), and its F0 tint.
    pub specular: f32,
    pub specular_color: Vec3,
    /// KHR_materials_clearcoat: a clear dielectric (ior 1.5) layer on top.
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    /// KHR_materials_sheen: a cloth-like rim (Charlie distribution) under the clearcoat, over the base.
    pub sheen_color: Vec3,
    pub sheen_roughness: f32,
}

impl Default for Pbr {
    fn default() -> Self {
        Self {
            metallic: 1.0,
            roughness: 1.0,
            occlusion_strength: 1.0,
            normal_scale: 1.0,
            ior: 1.5,
            specular: 1.0,
            specular_color: Vec3::ONE,
            clearcoat: 0.0,
            clearcoat_roughness: 0.0,
            sheen_color: Vec3::ZERO,
            sheen_roughness: 0.0,
        }
    }
}

/// How a surface is lit, and with what.
///
/// Classic `Material` uses X3D's Blinn-Phong equation; `PhysicalMaterial`
/// (`pbr` is `Some`) uses metallic-roughness PBR; unlit surfaces just show
/// their colour.
#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    pub diffuse: Vec3,
    pub emissive: Vec3,
    pub specular: Vec3,
    /// 0..1; the exponent is `shininess × 128`.
    pub shininess: f32,
    pub ambient_intensity: f32,
    /// 0 = opaque, 1 = invisible.
    pub transparency: f32,
    /// Unlit: colour = emissive (or the geometry's colours). Lines, points,
    /// UnlitMaterial and shapes without any material are unlit in X3D.
    pub unlit: bool,
    /// `Some` for PhysicalMaterial. `diffuse` then holds `baseColor`.
    pub pbr: Option<Pbr>,
    pub textures: Textures,
    /// TextureTransform / TextureTransformMatrix3D, applied to `Vertex::texcoord`.
    pub texture_matrix: Mat4,
    /// Lines and points: width in pixels (LineProperties `linewidthScaleFactor`,
    /// PointProperties `pointSizeScaleFactor`; X3D's nominal size is 1 px).
    pub line_width: f32,
    /// A ComposedShader replacing the built-in shading: index into [`Scene::shaders`].
    pub shader: Option<u32>,
    /// PointProperties in full (the GPU point-cloud path reads it; see `x3d-render`'s `points.rs`).
    pub point: Option<PointStyle>,
    /// FillProperties (polygons only): hatching over the fill, or instead of it.
    pub fill: Option<FillStyle>,
    /// TwoSidedMaterial: what back faces are lit with (used when `separate` is set).
    pub back: Option<BackMaterial>,
    /// X3D 4 `Appearance.alphaMode`: how the final alpha is used.
    pub alpha_mode: AlphaMode,
    /// X3D 4 `Appearance.alphaCutoff` (MASK: below it the fragment is not drawn).
    pub alpha_cutoff: f32,
}

/// X3D `TwoSidedMaterial`'s back fields (19775-1 12.4.9). With `separate` (`separateBackColor`), faces seen
/// from behind are lit with these; without it, with the front fields, as a plain Material.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackMaterial {
    pub separate: bool,
    pub diffuse: Vec3,
    pub emissive: Vec3,
    pub specular: Vec3,
    pub shininess: f32,
    pub ambient_intensity: f32,
    pub transparency: f32,
}

impl Default for BackMaterial {
    fn default() -> Self {
        Self {
            separate: false,
            diffuse: Vec3::splat(0.8),
            emissive: Vec3::ZERO,
            specular: Vec3::ZERO,
            shininess: 0.2,
            ambient_intensity: 0.2,
            transparency: 0.0,
        }
    }
}

/// X3D `FillProperties` (19775-1 12.4.3): `filled` draws the surface as usual, `hatched` draws lines of
/// `hatch_color` across it in screen space. Styles (ISO/IEC 9973): 1 horizontal, 2 vertical, 3 positive
/// slope, 4 negative slope, 5 horizontal and vertical, 6 both diagonals; others draw no hatch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FillStyle {
    pub filled: bool,
    pub hatched: bool,
    pub hatch_color: Vec3,
    pub hatch_style: u8,
}

/// X3D `PointProperties`: a point's size in pixels is
/// `clamp(scale / (a0 + a1·d + a2·d²), min, max)` at distance `d`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointStyle {
    pub scale: f32,
    pub min: f32,
    pub max: f32,
    pub attenuation: Vec3,
}

impl PointStyle {
    /// Size in pixels at `distance`.
    pub fn size(&self, distance: f32) -> f32 {
        let a = self.attenuation;
        let k = (a.x + a.y * distance + a.z * distance * distance).max(1e-6);
        (self.scale / k).clamp(self.min.min(self.max), self.max.max(self.min))
    }
}

/// A ComposedShader, ProgramShader or PackagedShader, as written in the file. The renderer translates it.
#[derive(Debug, Clone, PartialEq)]
pub struct ShaderSource {
    /// e.g. `ComposedShader "FacetShader"`.
    pub label: String,
    /// GLSL (X_ITE's dialect), or, with `language='WGSL'` (a project extension), WGSL modules whose `@vertex`
    /// and `@fragment` entry points draw directly (a PackagedShader's one module holds both).
    pub wgsl: bool,
    pub vertex: String,
    pub fragment: String,
    /// The shader's `<field>`s: name → index into [`Scene::shader_fields`].
    pub fields: Vec<(String, u32)>,
}

impl Default for Material {
    /// The defaults from the X3D spec (Material node).
    fn default() -> Self {
        Self {
            diffuse: Vec3::splat(0.8),
            emissive: Vec3::ZERO,
            specular: Vec3::ZERO,
            shininess: 0.2,
            ambient_intensity: 0.2,
            transparency: 0.0,
            unlit: false,
            pbr: None,
            textures: Textures::NONE,
            texture_matrix: Mat4::IDENTITY,
            line_width: 1.0,
            shader: None,
            point: None,
            fill: None,
            back: None,
            alpha_mode: AlphaMode::Auto,
            alpha_cutoff: 0.5,
        }
    }
}

impl Material {
    /// What X3D draws when a Shape has no Material at all: unlit white.
    pub const UNLIT_WHITE: Self = Self {
        diffuse: Vec3::ONE,
        emissive: Vec3::ONE,
        specular: Vec3::ZERO,
        shininess: 0.2,
        ambient_intensity: 0.0,
        transparency: 0.0,
        unlit: true,
        pbr: None,
        textures: Textures::NONE,
        texture_matrix: Mat4::IDENTITY,
        line_width: 1.0,
        shader: None,
        point: None,
        fill: None,
        back: None,
        alpha_mode: AlphaMode::Auto,
        alpha_cutoff: 0.5,
    };

    pub fn is_transparent(&self) -> bool {
        self.transparency > 0.0 || self.back.is_some_and(|b| b.separate && b.transparency > 0.0)
    }

    /// Is this drawn blended (sorted, after the opaque shapes), given whether its texture, vertex
    /// colours or the like carry alpha? X3D 4 `Appearance.alphaMode` decides; AUTO looks.
    pub fn blends(&self, has_alpha: bool) -> bool {
        match self.alpha_mode {
            AlphaMode::Auto => self.is_transparent() || has_alpha,
            AlphaMode::Opaque | AlphaMode::Mask => false,
            AlphaMode::Blend => true,
        }
    }
}

/// X3D 4 `Appearance.alphaMode` (the glTF alpha modes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlphaMode {
    /// Blend when the material's transparency, a texture or vertex colours have alpha (X3D 3).
    #[default]
    Auto,
    /// Alpha is ignored: fully opaque.
    Opaque,
    /// Alpha test: drawn opaque where alpha ≥ `alphaCutoff`, not at all elsewhere.
    Mask,
    /// Always blended, even with no alpha anywhere.
    Blend,
}

impl AlphaMode {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().trim_matches('"') {
            "AUTO" => Self::Auto,
            "OPAQUE" => Self::Opaque,
            "MASK" => Self::Mask,
            "BLEND" => Self::Blend,
            _ => return None,
        })
    }
}

/// One "draw this mesh, here, like this".
#[derive(Debug, Clone)]
pub struct Draw {
    pub mesh: Arc<Mesh>,
    /// Local → world.
    pub transform: Mat4,
    pub material: Material,
    /// The light scopes (groups holding `global='false'` lights) this draw is inside.
    pub scopes: Arc<[u32]>,
    /// The ClipPlanes ([`Scene::clip_planes`]) that cut this draw.
    pub clips: Arc<[u32]>,
    /// The innermost Anchor around it ([`Scene::anchors`]): clicking it follows the link.
    pub anchor: Option<u32>,
    /// Its layer (0 outside a LayerSet; see [`crate::layering`]).
    pub layer: u32,
    /// The transform node this draw hangs from: `transform` is its world matrix.
    pub node: u32,
    /// Index into [`Scene::materials`]; `material` mirrors it, kept live by events.
    pub material_id: u32,
    /// Animated Switches above this draw, and which child it is in each.
    pub switches: Arc<[SwitchGuard]>,
    /// The LOD levels this draw belongs to (outermost first). Empty for
    /// most draws. The renderer shows the draw only when, for every tag,
    /// the camera's distance picks that level.
    pub lod: Arc<[LodTag]>,
    /// Index into [`Scene::labels`]: the named thing this draw belongs to (perception, S7).
    pub label: u32,
    /// The pointing-device sensors that sense this draw, nearest first (see [`crate::pointer`]).
    pub sensors: Arc<[crate::pointer::SensorRef]>,
    /// The LocalFog it is inside ([`Scene::local_fogs`]): it replaces the scene's Fog here.
    pub fog: Option<u32>,
    /// X3D 4 `Shape.castShadow` (default TRUE): FALSE keeps it out of every shadow map.
    pub cast_shadow: bool,
    /// How many PickableGroups around it have `pickable` FALSE now: pick sensors pass it by unless 0
    /// (38.4.2; `set_pickable` changes it, see [`crate::runtime::Target::Pickable`]).
    pub unpickable: u16,
}

/// A named thing a viewer can see (S7 perception): the nearest DEF above (or on) the Shape or
/// GaussianSplats, and the PROTO instance it sits in, with the traits that PROTO claims.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Label {
    /// The nearest DEF on the node or an ancestor ("" when there is none). Inside a PROTO body this is
    /// the expanded (prefixed) DEF.
    pub def: String,
    /// The X3D node type that was drawn (`Shape`, `GaussianSplats`).
    pub kind: String,
    /// The innermost PROTO instance it is part of: (instance DEF or a made-up name, PROTO name, traits).
    pub instance: Option<(String, String, Vec<String>)>,
}

/// X3D `Anchor`: a click on what is inside it follows the first of `links` a host can follow.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Anchor {
    pub description: String,
    /// The `parameter` strings (`target=_blank`, …), for a host that opens web pages.
    pub parameter: Vec<String>,
    pub links: Vec<Link>,
}

/// Where an Anchor's url leads.
#[derive(Debug, Clone, PartialEq)]
pub enum Link {
    /// `#name`: a Viewpoint of this scene (by DEF, or else by description).
    Viewpoint(String),
    /// Another X3D file next to this one, and the Viewpoint in it after `#`, if any.
    File { path: PathBuf, viewpoint: Option<String> },
    /// Anything else (a web page): for a browser to open.
    Web(String),
}

/// X3D `ClipPlane`: `plane` (a, b, c, d) keeps the points where a·x + b·y + c·z + d ≥ 0, in the space of
/// transform node `node`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipPlane {
    pub plane: glam::Vec4,
    pub node: u32,
    pub enabled: bool,
}

impl ClipPlane {
    /// The plane in world space, given its node's local → world matrix.
    pub fn world(&self, m: Mat4) -> glam::Vec4 {
        let p = m.inverse().transpose() * self.plane;
        let len = p.truncate().length();
        if len > 0.0 { p / len } else { self.plane }
    }
}

/// "This draw is under child `child` of Switch number `switch`."
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwitchGuard {
    pub switch: u32,
    pub child: u32,
}

/// "This draw is level `level` of LOD number `group`."
#[derive(Debug, Clone, PartialEq)]
pub struct LodTag {
    pub group: u32,
    pub level: u32,
    /// The LOD's `center`, in world space.
    pub center: Vec3,
    /// X3D `range`: level *i* is used while the distance is below `range[i]`
    /// (and at or above `range[i − 1]`); past the last range, the last level.
    pub range: Arc<[f32]>,
    /// How many levels (child nodes) the LOD has. Past the last range a LOD with fewer
    /// children than `range.len() + 1` keeps showing its last child, as X3D's LOD rule says.
    pub levels: u32,
}

impl LodTag {
    /// Which level an LOD with this `range` picks at distance `d`.
    ///
    /// ```
    /// use x3d_scene::scene::LodTag;
    /// assert_eq!(LodTag::level_at(&[10.0, 50.0], 5.0), 0);
    /// assert_eq!(LodTag::level_at(&[10.0, 50.0], 20.0), 1);
    /// assert_eq!(LodTag::level_at(&[10.0, 50.0], 900.0), 2);
    /// ```
    pub fn level_at(range: &[f32], d: f32) -> u32 {
        range.iter().take_while(|&&r| d >= r).count() as u32
    }

    /// The level an LOD with `levels` children and this `range` shows at distance `d`: like
    /// [`LodTag::level_at`], but never past the last child.
    ///
    /// ```
    /// use x3d_scene::scene::LodTag;
    /// // Two children, three ranges: far away still shows the second child.
    /// assert_eq!(LodTag::shown_at(&[10.0, 50.0, 100.0], 2, 900.0), 1);
    /// assert_eq!(LodTag::shown_at(&[10.0, 50.0], 3, 900.0), 2);
    /// ```
    pub fn shown_at(range: &[f32], levels: u32, d: f32) -> u32 {
        Self::level_at(range, d).min(levels.saturating_sub(1))
    }

    /// Is this tag's level the one picked for a camera at `eye`?
    pub fn active(&self, eye: Vec3) -> bool {
        Self::shown_at(&self.range, self.levels, eye.distance(self.center)) == self.level
    }
}

impl Draw {
    pub fn world_bounds(&self) -> Aabb {
        self.mesh.bounds.transformed(&self.transform)
    }
}

/// The three X3D light types, already in world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightKind {
    Directional {
        direction: Vec3,
    },
    Point {
        location: Vec3,
        attenuation: Vec3,
        radius: f32,
    },
    Spot {
        location: Vec3,
        direction: Vec3,
        attenuation: Vec3,
        radius: f32,
        /// Radians: full intensity inside this half-angle…
        beam_width: f32,
        /// …and nothing outside this one.
        cut_off_angle: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Light {
    pub kind: LightKind,
    pub color: Vec3,
    pub intensity: f32,
    pub ambient_intensity: f32,
    /// `global='false'` lights only light their own group: draws whose
    /// `scopes` contain this id. `None` lights everything.
    pub scope: Option<u32>,
    /// `on='false'` (or switched off by an event).
    pub on: bool,
    /// X3D 4 `shadows`: this light casts shadows (when the renderer has them on).
    pub shadows: bool,
    /// X3D 4 `shadowIntensity` (0 = no darkening, 1 = full shadow).
    pub shadow_intensity: f32,
    /// The transform node the light sits under ([`Scene::nodes`]).
    pub node: u32,
    /// Its layer: it lights only that layer's draws.
    pub layer: u32,
    /// `kind` in the node's own space; `kind` is this placed in the world.
    pub local: LightKind,
}

impl Light {
    /// Does this light reach a draw inside these scopes?
    pub fn reaches(&self, scopes: &[u32]) -> bool {
        self.scope.is_none_or(|s| scopes.contains(&s))
    }
}

impl Light {
    /// The same light seen through a transform (used when an Inline is placed).
    pub fn transformed(&self, m: &Mat4) -> Self {
        Self { kind: self.kind.transformed(m), ..*self }
    }

    /// `local` placed by a node's world matrix.
    pub fn local_in(&self, m: &Mat4) -> LightKind {
        self.local.transformed(m)
    }
}

impl LightKind {
    /// The same light seen through a transform.
    pub fn transformed(&self, m: &Mat4) -> Self {
        let dir = |d: Vec3| m.transform_vector3(d).normalize_or(d);
        let radius_scale = m.to_scale_rotation_translation().0.max_element();
        match *self {
            LightKind::Directional { direction } => LightKind::Directional { direction: dir(direction) },
            LightKind::Point { location, attenuation, radius } => {
                LightKind::Point { location: m.transform_point3(location), attenuation, radius: radius * radius_scale }
            }
            LightKind::Spot { location, direction, attenuation, radius, beam_width, cut_off_angle } => {
                LightKind::Spot {
                    location: m.transform_point3(location),
                    direction: dir(direction),
                    attenuation,
                    radius: radius * radius_scale,
                    beam_width,
                    cut_off_angle,
                }
            }
        }
    }
}

impl Light {
    /// The NavigationInfo headlight: a white directional light along the
    /// camera's view direction.
    pub fn headlight(view_direction: Vec3) -> Self {
        Self {
            kind: LightKind::Directional { direction: view_direction },
            color: Vec3::ONE,
            intensity: 1.0,
            ambient_intensity: 0.0,
            scope: None,
            layer: 0,
            on: true,
            shadows: false,
            shadow_intensity: 1.0,
            node: 0,
            local: LightKind::Directional { direction: view_direction },
        }
    }
}

/// A camera position from a `<Viewpoint>`, in world space.
#[derive(Debug, Clone, PartialEq)]
pub struct Viewpoint {
    pub description: String,
    pub position: Vec3,
    pub orientation: Quat,
    /// Radians. X3D applies it to the *smaller* screen dimension.
    pub field_of_view: f32,
    pub center_of_rotation: Vec3,
    /// Its DEF ("" if none): what an Anchor's `#name` looks for first.
    pub def: String,
    /// Offered to the user (a viewer's next-viewpoint key, a menu). False inside a ViewpointGroup with
    /// `displayed` FALSE: still bindable by events.
    pub displayed: bool,
    /// An OrthoViewpoint: its `fieldOfView` box (min x, min y, max x, max y), seen in parallel projection.
    pub ortho: Option<[f32; 4]>,
    /// `jump`: binding it moves the viewer there (FALSE: the view stays where it was, 23.3.1).
    pub jump: bool,
}

impl Default for Viewpoint {
    fn default() -> Self {
        Self {
            description: String::new(),
            position: Vec3::new(0.0, 0.0, 10.0),
            orientation: Quat::IDENTITY,
            field_of_view: std::f32::consts::FRAC_PI_4,
            center_of_rotation: Vec3::ZERO,
            def: String::new(),
            displayed: true,
            jump: true,
            ortho: None,
        }
    }
}

impl Viewpoint {
    /// X3D cameras look down their local −Z axis.
    pub fn forward(&self) -> Vec3 {
        self.orientation * Vec3::NEG_Z
    }
    pub fn up(&self) -> Vec3 {
        self.orientation * Vec3::Y
    }
}

/// The first `<Fog>`: blends what is drawn toward `color` with the distance from the camera
/// (19775-1 section 24.2.1: LINEAR `(range - d) / range`, EXPONENTIAL `exp(-d / (range - d))`, both from the eye).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fog {
    pub color: Vec3,
    pub exponential: bool,
    pub visibility_range: f32,
}

/// The first `<Background>`: sky colours from the zenith down.
#[derive(Debug, Clone, PartialEq)]
pub struct Background {
    pub sky_colors: Vec<Vec3>,
    pub sky_angles: Vec<f32>,
    pub ground_colors: Vec<Vec3>,
    pub ground_angles: Vec<f32>,
    pub transparency: f32,
    /// The panorama at infinity, in the GPU's cube-face order (+X −X +Y −Y +Z −Z, as [`CubeMap`]): Background
    /// `rightUrl`…`frontUrl`, or TextureBackground's textures. A missing face (or the clear parts of an image)
    /// shows the sky and ground colours behind it.
    pub panorama: [Option<TextureRef>; 6],
}

impl Default for Background {
    fn default() -> Self {
        Self {
            sky_colors: vec![Vec3::ZERO],
            sky_angles: vec![],
            ground_colors: vec![],
            ground_angles: vec![],
            transparency: 0.0,
            panorama: Default::default(),
        }
    }
}

impl Background {
    /// A single clear colour (the zenith). Gradients are a LEARNING.md quest!
    /// One colour everywhere, no picture: a clear does it all, no sky pass needed.
    pub fn is_plain(&self) -> bool {
        self.sky_colors.len() <= 1 && self.ground_colors.is_empty() && self.panorama.iter().all(Option::is_none)
    }

    pub fn clear_color(&self) -> Vec4 {
        let c = self.sky_colors.first().copied().unwrap_or(Vec3::ZERO);
        c.extend(1.0 - self.transparency)
    }
}

/// Everything the renderer needs.
#[derive(Debug, Clone, Default)]
pub struct Scene {
    /// Every Inline: where its content goes and what is loaded there now ([`crate::inline`]).
    pub inlines: Vec<crate::inline::Slot>,
    /// EXPORT statements of this file: (the name it is exported AS, its DEF).
    pub exports: Vec<(String, String)>,
    pub draws: Vec<Draw>,
    /// The named things draws and splat clouds belong to (S7 perception); `Draw::label` indexes it.
    pub labels: Vec<Label>,
    /// ParticleSystems (drawn on GPUs with compute).
    pub particles: Vec<ParticleSystem>,
    /// GaussianSplats (drawn on GPUs with compute).
    pub splats: Vec<SplatCloud>,
    pub lights: Vec<Light>,
    pub viewpoints: Vec<Viewpoint>,
    pub background: Background,
    /// The first `Fog` with a visibilityRange above 0.
    pub fog: Option<Fog>,
    /// LocalFogs (X3D 4.1 Environmental effects): each fogs only what is beside it in its group
    /// and below (see [`Draw::fog`]).
    pub local_fogs: Vec<Fog>,
    /// The first `EnvironmentLight` (image-based lighting), if any.
    pub environment: Option<Environment>,
    /// NavigationInfo `headlight` (true unless a scene turns it off).
    pub headlight: bool,
    /// The first NavigationInfo's `type`, `speed` and `avatarSize`.
    pub navigation: crate::navigate::Navigation,
    pub report: Report,
    /// How many LOD nodes the draws' `LodTag`s refer to.
    pub lod_groups: u32,
    /// How many light scopes the lights and draws refer to.
    pub light_scopes: u32,
    /// X3D `ClipPlane`s: each cuts away what is on its negative side, for its siblings and what is below them.
    pub clip_planes: Vec<ClipPlane>,
    /// X3D 4 TextureProjector and TextureProjectorParallel (see [`crate::projector`]).
    pub projectors: Vec<crate::projector::Projector>,
    /// Every distinct 3D texture (PixelTexture3D, ComposedTexture3D, ImageTexture3D); DEF/USE share an index.
    pub textures_3d: Vec<crate::texture3d::Texture3D>,
    /// VolumeData, SegmentedVolumeData and IsoSurfaceVolumeData (see [`crate::volume`]).
    pub volumes: Vec<crate::volume::Volume>,
    /// RenderedTextures (X3D 4.1), by first use; draws show them through [`TextureRef::rendered_id`].
    pub rendered_textures: Vec<RenderedTexture>,
    /// X3D `Anchor`s (see [`Draw::anchor`]).
    pub anchors: Vec<Anchor>,
    /// X3D Layering: layer 0 (outside the LayerSet) then the LayerSet's layers; empty without one.
    pub layers: Vec<crate::layering::Layer>,
    /// The LayerSet's `order`: the layers drawn, back to front.
    pub layer_order: Vec<u32>,
    /// Layouts, parents before children (see [`crate::layering`]).
    pub layouts: Vec<crate::layering::LayoutBox>,
    /// The window's size in pixels, as last told by [`Scene::set_viewport`].
    pub viewport_px: glam::Vec2,

    // --- the live part (see `runtime`) ---
    /// The transform tree; node 0 is the root. Parents come before children.
    pub nodes: Vec<TransformNode>,
    /// Every distinct material; draws refer to them by `material_id`.
    pub materials: Vec<crate::Material>,
    /// `whichChoice` of each Switch that events can change.
    pub switches: Vec<i32>,
    /// ComposedShaders; materials refer to them by index.
    pub shaders: Vec<ShaderSource>,
    /// Current values of ComposedShader fields (events can change them).
    pub shader_fields: Vec<Value>,
    /// TimeSensors, interpolators and ROUTEs.
    pub animation: Animation,
    /// Coordinates that a CoordinateInterpolator reshapes, with the polygons to re-tessellate.
    pub morphs: Vec<Morph>,
    /// HAnim skins (and displaced segments), posed into their morphs when their joints move.
    pub skins: Vec<crate::hanim::Skin>,
    /// HAnimMotions, played onto their joints by [`Scene::step_motions`].
    pub motions: Vec<crate::hanim::Motion>,
    /// HAnimPoses (X3D 4.1), run by [`Scene::step_poses`] and their events.
    pub poses: Vec<crate::hanim::Pose>,
    /// The frame geospatial coordinates are drawn in, when the scene has any ([`crate::geo`]).
    pub geo: Option<crate::geo::GeoFrame>,
    /// MovieTextures, played by their materials' texture matrices ([`crate::movie`]).
    pub movies: Vec<crate::movie::Movie>,
    /// DIS: EspduTransforms, radio PDU nodes and DISEntityManagers ([`crate::dis`]).
    pub dis: crate::dis::Dis,
    /// GeoLODs: streamed terrain tiles ([`crate::geolod`]).
    pub geo_lods: Vec<crate::geolod::GeoLod>,
    /// How many pixels of screen-space error make a GeoLOD without a `range` load its children (0: the default, 2).
    pub geo_pixel_error: f32,
    /// Scenes Scripts made with `Browser.createX3DFromString`, and where they were added ([`crate::browser`]).
    pub created: Vec<crate::browser::Created>,
    /// Scripts with Wasm code (project extension), run by a `ScriptHost`.
    pub scripts: Vec<ScriptDecl>,
    /// PROTO instance fields as an SAI client sees them: (instance DEF, field) →
    /// the (DEF, field) pairs inside the expanded instance.
    pub proto_fields: std::collections::BTreeMap<(String, String), Vec<(String, String)>>,
    /// X3D 4 Sound graphs (SpatialSound, Sound, AudioDestination…), played by a host; see `sound`.
    pub sounds: Vec<crate::sound::SoundGraph>,
    /// Sound fields events changed since the host last took them ([`Scene::take_sound_events`]).
    pub sound_events: Vec<crate::sound::SoundEvent>,
    /// X3D 4 RigidBodyCollections, simulated by a host (the `x3d-physics` crate); see `physics`.
    pub physics: Vec<crate::physics::BodyCollection>,
    /// X3D 4 CollisionSensors (see [`crate::physics::CollisionSensor`]).
    pub collision_sensors: Vec<crate::physics::CollisionSensor>,
    /// Surfaces with X3D 4 AcousticProperties (see [`crate::sound::Room`]).
    pub acoustics: Vec<crate::sound::AcousticSurface>,
    /// The DEFs this scene shares over the network (S8): the `<MetadataString name='sync'>` list. Ops for any
    /// other DEF are refused ([`crate::net::Book`]).
    pub shared: Vec<String>,
}

/// A Coordinate that a CoordinateInterpolator drives (`ROUTE CI.value_changed TO CO.set_point`). The interpolator's
/// rows are kept here; each new fraction blends two rows, re-tessellates [`Morph::polys`] with those points (so
/// normals follow the new shape) and leaves the result in [`Morph::vertices`] for the renderer to upload into the
/// buffer of [`Morph::mesh`]. The vertex count never changes: the faces are the same, only the points move.
#[derive(Debug, Clone)]
pub struct Morph {
    /// DEF of the Coordinate, for live readers (`Viewer.read_coords`).
    pub def: String,
    pub mesh: Arc<Mesh>,
    pub polys: crate::geometry::Polygons,
    /// The interpolator's key, and its keyValue as `key.len()` rows of `polys.points.len()` points.
    pub key: Vec<f32>,
    pub rows: Vec<Vec3>,
    /// The points now (the Coordinate's own until an event arrives).
    pub points: Vec<Vec3>,
    pub vertices: Vec<Vertex>,
    /// Bumped on every new shape.
    pub generation: u64,
}

impl Morph {
    /// Set the points for fraction `f` (keys bracketed as for every interpolator). False if the rows don't fit.
    pub fn blend(&mut self, f: f32) -> bool {
        let n = self.polys.points.len();
        if n == 0 || self.key.is_empty() || self.rows.len() != self.key.len() * n {
            return false;
        }
        let (lo, hi, t) = crate::runtime::bracket(&self.key, f);
        let (a, b) = (&self.rows[lo * n..(lo + 1) * n], &self.rows[hi * n..(hi + 1) * n]);
        let points: Vec<Vec3> = a.iter().zip(b).map(|(p, q)| p.lerp(*q, t)).collect();
        self.set_points(&points)
    }

    /// Take new points (as many as the Coordinate had). False if the count differs.
    pub fn set_points(&mut self, points: &[Vec3]) -> bool {
        if points.len() != self.polys.points.len() || points.is_empty() {
            return false;
        }
        self.points = points.to_vec();
        let mut polys = self.polys.clone();
        polys.points.clone_from(&self.points);
        let mesh = polys.tessellate_unwelded();
        if mesh.vertices.len() != self.mesh.vertices.len() {
            return false;
        }
        self.vertices = mesh.vertices;
        self.generation += 1;
        true
    }
}

/// An X3D 4.1 `GaussianSplats`. Drawn as 3D Gaussian splats (sorted, alpha "over"), or additively as glowing
/// points when it is a gravity cloud (masses as a `MetadataFloat`) or asks for it
/// (`<MetadataString name='draw' value='"additive"'/>`). Masses and velocities, when the node carries them as
/// `MetadataFloat`s, make it a cloud that gravity can move.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SplatCloud {
    /// The transform node it hangs from.
    pub node: u32,
    /// Its DEF name ("" when it has none): what a deform Script names.
    pub def: String,
    /// Index into [`Scene::labels`] (perception, S7).
    pub label: u32,
    pub position: Vec<Vec3>,
    /// Linear RGB and opacity.
    pub color: Vec<[f32; 4]>,
    /// The longest axis, in units of the width, and the width.
    pub axis: Vec<[f32; 4]>,
    /// MetadataFloat `velocity` (3 a splat) and `mass` (1 a splat); empty when absent.
    pub velocity: Vec<Vec3>,
    pub mass: Vec<f32>,
    /// MetadataFloat `softening`.
    pub softening: f32,
    /// MetadataFloat `stretch`: drawn length = min(max, a + b × speed) widths; zero to use `axis`.
    pub stretch: [f32; 3],
    /// `orientations` as unit quaternions x y z w (identity where absent).
    pub rotation: Vec<[f32; 4]>,
    /// `scales`, linear (1 1 1 where absent).
    pub scale: Vec<Vec3>,
    /// Display-referred colour (0.5 + C0 × SH DC, clamped) and opacity: what 3DGS renderers blend.
    pub display: Vec<[f32; 4]>,
    /// Drawn additively (glow) instead of as 3D Gaussians.
    pub additive: bool,
    /// Spherical harmonics degree 1..=3 (0 = colour only), the view-dependent colour of 3DGS.
    pub sh_degree: u8,
    /// SH coefficients above degree 0: per splat `K × 3` (K = 3, 8, 15), coefficient-major, channel fastest.
    pub sh: Vec<f32>,
}

/// An X3D `ParticleSystem`, reduced to what one GPU kernel needs.
#[derive(Debug, Clone, PartialEq)]
pub struct ParticleSystem {
    /// The transform node it hangs from.
    pub node: u32,
    pub count: u32,
    pub life: f32,
    pub life_variation: f32,
    pub position: Vec3,
    /// Unit emitter axis; `cos_cone` = cos of the cone's half angle (−1 = every direction).
    pub direction: Vec3,
    pub cos_cone: f32,
    pub speed: f32,
    pub variation: f32,
    /// Sum of force / mass.
    pub acceleration: Vec3,
    pub wind: Vec3,
    /// How fast the velocity follows the wind, 1/s (0 = no wind).
    pub drag: f32,
    pub size: glam::Vec2,
    pub color: Vec3,
    pub alpha: f32,
    /// (colorKey, colour) pairs over a particle's life; at most 8.
    pub ramp: Vec<(f32, Vec3)>,
    /// Where particles are born, beyond a point (in the system's own space).
    pub emitter: EmitterShape,
    /// BoundedPhysicsModel geometry as triangles (3 points each): particles bounce off them. At most
    /// [`ParticleSystem::MAX_BOUNDS`] triangles.
    pub bounds: Vec<Vec3>,
    pub geometry: ParticleGeometry,
    /// The Appearance's texture, drawn on each particle.
    pub texture: Option<TextureRef>,
    /// (texCoordKey, texture rectangle `min.x min.y max.x max.y`) over a particle's life; at most 8.
    pub tex_ramp: Vec<(f32, glam::Vec4)>,
}

impl ParticleSystem {
    /// Most BoundedPhysicsModel triangles kept (each particle tests each one, each step).
    pub const MAX_BOUNDS: usize = 256;
    /// Most emitter segments or triangles kept.
    pub const MAX_EMITTER: usize = 8192;
}

/// X3D emitters that are not a single point.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum EmitterShape {
    /// PointEmitter, ConeEmitter, ExplosionEmitter: at [`ParticleSystem::position`].
    #[default]
    Point,
    /// PolylineEmitter: anywhere along these segments (2 points each), by length.
    Polyline(Vec<Vec3>),
    /// SurfaceEmitter: anywhere on these triangles (3 points each), by area, along their normals.
    Surface(Vec<Vec3>),
    /// VolumeEmitter: anywhere inside the closed surface these triangles make.
    Volume(Vec<Vec3>),
}

/// ParticleSystem `geometryType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ParticleGeometry {
    /// QUAD and SPRITE: camera-facing squares of `particleSize`.
    #[default]
    Quad,
    Triangle,
    /// Lines of length `particleSize.y` along the particle's velocity.
    Line,
    /// One-pixel points (drawn 2 px across).
    Point,
}

impl ParticleGeometry {
    pub fn code(self) -> u32 {
        match self {
            Self::Quad => 0,
            Self::Triangle => 1,
            Self::Line => 2,
            Self::Point => 3,
        }
    }
}

impl Scene {
    /// Record a Sound field event: update the field text in [`Scene::sounds`] (so `sound_graph` and
    /// poses read the value now) and queue it for the host, latest value per (DEF, field).
    pub(crate) fn sound_event(&mut self, def: &str, field: &str, value: String) {
        if !crate::sound::set_field(&mut self.sounds, def, field, &value) {
            return;
        }
        if let Some(e) = self.sound_events.iter_mut().find(|e| e.def == def && e.field == field) {
            e.value = value;
        } else if self.sound_events.len() < 4096 {
            self.sound_events.push(crate::sound::SoundEvent { def: def.to_owned(), field: field.to_owned(), value });
        }
    }

    /// The Sound field changes since the last call, oldest first (see [`crate::sound::SoundEvent`]).
    pub fn take_sound_events(&mut self) -> Vec<crate::sound::SoundEvent> {
        std::mem::take(&mut self.sound_events)
    }

    /// Add an inlined scene's contents, placed by `m`. Its Background and
    /// NavigationInfo don't bind (X3D: only the main scene's do).
    /// `scopes`, `clips`: the light scopes the Inline itself sits in and the ClipPlanes that cut it; `sensors`: the pointing-device sensors around it
    /// (nearest first), which sense its shapes too.
    pub fn splice(
        &mut self,
        child: &Scene,
        m: Mat4,
        parent_node: u32,
        (scopes, clips, anchor, layer): (&[u32], &[u32], Option<u32>, u32),
        sensors: &[crate::pointer::SensorRef],
        from: &str,
    ) {
        let clip_offset = self.clip_planes.len() as u32;
        let anchor_offset = self.anchors.len() as u32;
        let scope_offset = self.light_scopes;
        let anim_offset = self.animation.nodes.len() as u32;
        // The child's sensors are deeper than any around the Inline.
        let sensor_base = sensors.iter().map(|r| r.level + 1).max().unwrap_or(0);
        let lod_offset = self.lod_groups;
        let o = Offsets {
            nodes: self.nodes.len() as u32,
            materials: self.materials.len() as u32,
            lights: self.lights.len() as u32,
            switches: self.switches.len() as u32,
            shader_fields: self.shader_fields.len() as u32,
            morphs: self.morphs.len() as u32,
            skins: self.skins.len() as u32,
            motions: self.motions.len() as u32,
            draws: self.draws.len() as u32,
            geo_lods: self.geo_lods.len() as u32,
            movies: self.movies.len() as u32,
            poses: self.poses.len() as u32,
            espdus: self.dis.espdus.len() as u32,
            radios: self.dis.radios.len() as u32,
            dis_managers: self.dis.managers.len() as u32,
        };
        let shader_offset = self.shaders.len() as u32;
        // The child's root hangs under the Inline's node; its other nodes keep
        // their parents, renumbered.
        self.nodes.extend(child.nodes.iter().map(|n| TransformNode {
            parent: Some(n.parent.map_or(parent_node, |p| p + o.nodes)),
            world: m * n.world,
            ..*n
        }));
        let shift_shader =
            |m: &crate::Material| crate::Material { shader: m.shader.map(|s| s + shader_offset), ..m.clone() };
        self.materials.extend(child.materials.iter().map(shift_shader));
        self.shaders.extend(child.shaders.iter().map(|s| ShaderSource {
            fields: s.fields.iter().map(|(n, i)| (n.clone(), i + o.shader_fields)).collect(),
            ..s.clone()
        }));
        self.switches.extend(child.switches.iter().copied());
        self.shader_fields.extend(child.shader_fields.iter().copied());
        self.morphs.extend(child.morphs.iter().cloned());
        self.absorb_hanim(child, o.nodes, o.morphs);
        self.movies.extend(child.movies.iter().map(|m| crate::movie::Movie {
            materials: m.materials.iter().map(|&(id, base)| (id + o.materials, base)).collect(),
            ..m.clone()
        }));
        let lod_base = self.geo_lods.len() as u32;
        self.geo_lods.extend(child.geo_lods.iter().map(|l| crate::geolod::GeoLod {
            node: l.node + o.nodes,
            switch: l.switch + o.switches,
            parent: l.parent.map(|p| p + lod_base),
            ..l.clone()
        }));
        let label_offset = self.labels.len() as u32;
        self.labels.extend(child.labels.iter().cloned());
        let fog_offset = self.local_fogs.len() as u32;
        self.local_fogs.extend(child.local_fogs.iter().copied());
        self.draws.extend(child.draws.iter().map(|d| {
            Draw {
                label: d.label + label_offset,
                transform: m * d.transform,
                node: d.node + o.nodes,
                material: shift_shader(&d.material),
                material_id: d.material_id + o.materials,
                switches: d.switches.iter().map(|g| SwitchGuard { switch: g.switch + o.switches, ..*g }).collect(),
                // LOD groups are numbered per scene: shift the child's past ours, and
                // move their centres along with everything else.
                lod: d
                    .lod
                    .iter()
                    .map(|t| LodTag { group: t.group + lod_offset, center: m.transform_point3(t.center), ..t.clone() })
                    .collect(),
                scopes: scopes.iter().copied().chain(d.scopes.iter().map(|s| s + scope_offset)).collect(),
                clips: clips.iter().copied().chain(d.clips.iter().map(|c| c + clip_offset)).collect(),
                anchor: d.anchor.map(|a| a + anchor_offset).or(anchor),
                fog: d.fog.map(|f| f + fog_offset),
                unpickable: d.unpickable,
                layer,
                sensors: d
                    .sensors
                    .iter()
                    .map(|r| crate::pointer::SensorRef { id: r.id + anim_offset, level: r.level + sensor_base })
                    .chain(sensors.iter().copied())
                    .collect(),
                ..d.clone()
            }
        }));
        self.clip_planes.extend(child.clip_planes.iter().map(|c| ClipPlane { node: c.node + o.nodes, ..*c }));
        self.projectors.extend(child.projectors.iter().map(|p| crate::projector::Projector {
            node: p.node + o.nodes,
            scope: p.scope.map(|s| s + scope_offset),
            layer,
            ..p.clone()
        }));
        self.anchors.extend(child.anchors.iter().cloned());
        let tex3d_offset = self.textures_3d.len() as u32;
        self.textures_3d.extend(child.textures_3d.iter().cloned());
        self.volumes.extend(child.volumes.iter().map(|v| {
            let mut ops = v.ops.clone();
            for op in &mut ops {
                if let crate::volume::StyleOp::Blended { voxels, .. } = op {
                    *voxels += tex3d_offset;
                }
            }
            let kind = match &v.kind {
                crate::volume::Kind::Segmented { ids, enabled } => {
                    crate::volume::Kind::Segmented { ids: ids.map(|i| i + tex3d_offset), enabled: enabled.clone() }
                }
                k => k.clone(),
            };
            crate::volume::Volume {
                node: v.node + o.nodes,
                layer,
                voxels: v.voxels + tex3d_offset,
                kind,
                ops,
                ..v.clone()
            }
        }));
        self.particles.extend(child.particles.iter().map(|p| ParticleSystem { node: p.node + o.nodes, ..p.clone() }));
        self.acoustics
            .extend(child.acoustics.iter().map(|a| crate::sound::AcousticSurface { draw: a.draw + o.draws, ..*a }));
        {
            let (_, rotation, _) = m.to_scale_rotation_translation();
            self.rendered_textures.extend(child.rendered_textures.iter().map(|r| RenderedTexture {
                exclude: r.exclude.iter().map(|d| d + o.draws).collect(),
                viewpoint: Viewpoint {
                    position: m.transform_point3(r.viewpoint.position),
                    orientation: rotation * r.viewpoint.orientation,
                    ..r.viewpoint.clone()
                },
                ..r.clone()
            }));
        }
        let layout_offset = self.layouts.len() as u32;
        self.layouts.extend(child.layouts.iter().map(|b| crate::layering::LayoutBox {
            node: b.node + o.nodes,
            parent: b.parent.map(|p| p + layout_offset),
            layer,
            ..*b
        }));
        self.lod_groups += child.lod_groups;
        self.light_scopes += child.light_scopes;
        self.lights.extend(child.lights.iter().map(|l| Light {
            scope: l.scope.map(|s| s + scope_offset),
            node: l.node + o.nodes,
            layer,
            ..l.transformed(&m)
        }));
        let inline_offset = self.inlines.len() as u32;
        self.animation.absorb(&child.animation, &o, inline_offset);
        // The child's own Inlines stay slots, renumbered.
        self.inlines.extend(child.inlines.iter().map(|s| crate::inline::Slot {
            parent: s.parent + o.nodes,
            place: m * s.place,
            scopes: scopes.iter().copied().chain(s.scopes.iter().map(|x| x + scope_offset)).collect(),
            clips: clips.iter().copied().chain(s.clips.iter().map(|c| c + clip_offset)).collect(),
            layer,
            copy: s.copy.as_ref().map(|c| crate::inline::Copy {
                anims: c.anims.start + anim_offset..c.anims.end + anim_offset,
                switch: c.switch + o.switches,
                exports: c.exports.iter().map(|(n, a)| (n.clone(), a + anim_offset)).collect(),
            }),
            ..s.clone()
        }));
        self.dis.absorb(&child.dis, o.nodes, o.switches, anim_offset);
        let (_, rotation, _) = m.to_scale_rotation_translation();
        self.viewpoints.extend(child.viewpoints.iter().map(|v| Viewpoint {
            position: m.transform_point3(v.position),
            orientation: rotation * v.orientation,
            center_of_rotation: m.transform_point3(v.center_of_rotation),
            ..v.clone()
        }));
        self.report.absorb(&child.report, from);
    }

    /// The world-space box around every draw (and volume).
    pub fn bounds(&self) -> Aabb {
        // Layer 0's: other layers have cameras of their own.
        let volumes = (self.volumes.iter().filter(|v| v.layer == 0))
            .map(|v| v.bounds().transformed(&self.nodes[v.node as usize].world));
        // A box that overflowed (a finite `scale='1e38 …'` times a finite point) would turn the
        // camera framed from these bounds into NaN, so it is left out of the framing.
        (self.draws.iter().filter(|d| d.layer == 0).map(Draw::world_bounds).chain(volumes))
            .filter(|b| b.min.is_finite() && b.max.is_finite())
            .fold(Aabb::EMPTY, Aabb::union)
    }

    /// The world-space box around every Gaussian splat (centres only), through each cloud's Transform.
    pub fn splat_bounds(&self) -> Aabb {
        self.splats
            .iter()
            .filter(|s| !s.position.is_empty())
            .map(|s| s.position.iter().copied().collect::<Aabb>().transformed(&self.nodes[s.node as usize].world))
            .fold(Aabb::EMPTY, Aabb::union)
    }

    /// Unique meshes (by pointer), in first-use order.
    pub fn unique_meshes(&self) -> Vec<Arc<Mesh>> {
        let mut out: Vec<Arc<Mesh>> = Vec::new();
        for d in &self.draws {
            if !out.iter().any(|m| Arc::ptr_eq(m, &d.mesh)) {
                out.push(Arc::clone(&d.mesh));
            }
        }
        out
    }
}

/// One `<field>` of a Script, as written.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScriptField {
    pub name: String,
    /// X3D type name, e.g. `SFVec3f`.
    pub ty: String,
    /// `initializeOnly`, `inputOnly`, `outputOnly` or `inputOutput`.
    pub access: String,
    /// The `value` attribute, unparsed (empty when absent).
    pub value: String,
}

/// Bulk data a Script reads and writes each tick, declared by
/// `<MetadataString name='bind' value='"Group DEF" "field" "rw"'/>` in the Script:
/// the field of every Transform child of that Group, in document order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScriptBind {
    pub field: String,
    /// The guest may write it back (`rw`), or only read it (`r`).
    pub writable: bool,
    /// Event-graph nodes (Transform targets), one per child.
    pub targets: Vec<u32>,
    /// When the DEF names a `GaussianSplats` instead of a Group: its index in
    /// [`Scene::splats`] (fields `positions`, `velocity`, `mass`).
    pub splat: Option<u32>,
}

/// A `Script` whose `url` names Wasm code (`*.wasm` or `data:application/wasm`)
/// or a WGSL compute kernel (`*.wgsl`, `data:text/wgsl`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScriptDecl {
    /// Its event-graph node.
    pub anim: u32,
    pub def: String,
    pub url: Vec<String>,
    pub fields: Vec<ScriptField>,
    pub binds: Vec<ScriptBind>,
    /// The Script's other `MetadataString`s (name, values), e.g. a WGSL Script's `entries`.
    pub meta: Vec<(String, Vec<String>)>,
    /// ECMAScript code, when the Script has no Wasm or WGSL url: the CDATA text or an inline
    /// `ecmascript:` / `javascript:` url, without that prefix. `None` with a `.js` url: a host loads it.
    pub source: Option<String>,
    /// Its SFNode / MFNode fields: (field name, the nodes in it).
    pub nodes: Vec<(String, Vec<NodeRef>)>,
}

/// A node a Script holds in an SFNode / MFNode field, and the nodes inside it (so
/// `shape.appearance.material` reaches the Material).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NodeRef {
    /// Its event-graph node, when events can change or read it.
    pub anim: Option<u32>,
    pub def: String,
    /// The X3D node type, e.g. `Transform`.
    pub type_name: String,
    /// Child nodes by containerField: (field, is MF, nodes).
    pub kids: Vec<(String, bool, Vec<NodeRef>)>,
}

impl ScriptDecl {
    /// Its code is ECMAScript (run by `ecmascript::JsHost`), rather than Wasm or WGSL.
    pub fn is_ecmascript(&self) -> bool {
        self.source.is_some() || (!self.is_wasm() && !self.is_wgsl() && self.js_url().is_some())
    }

    /// Its code is Wasm (run by `script::ScriptRunner`).
    pub fn is_wasm(&self) -> bool {
        self.url.iter().any(|u| {
            let u = u.trim();
            u.ends_with(".wasm") || u.starts_with("data:application/wasm")
        })
    }

    /// The first url naming a `.js` file.
    pub fn js_url(&self) -> Option<&str> {
        self.url.iter().map(|u| u.trim()).find(|u| u.ends_with(".js") || u.ends_with(".mjs"))
    }

    /// Its code is WGSL (a compute kernel, run by a GPU host) rather than Wasm.
    pub fn is_wgsl(&self) -> bool {
        self.url.iter().any(|u| {
            let u = u.trim();
            u.ends_with(".wgsl") || u.starts_with("data:text/wgsl")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aabb_from_points_and_transform() {
        let b: Aabb = [Vec3::ZERO, Vec3::ONE].into_iter().collect();
        assert_eq!(b.center(), Vec3::splat(0.5));
        let moved = b.transformed(&Mat4::from_translation(Vec3::X * 10.0));
        assert_eq!(moved.min, Vec3::new(10.0, 0.0, 0.0));
        assert!(Aabb::EMPTY.is_empty());
    }

    #[test]
    fn weld_merges_duplicates() {
        let v = Vertex { position: [0.0; 3], normal: [0.0, 0.0, 1.0], color: [1.0; 4], texcoord: [0.0; 3] };
        let mut m = Mesh::new(Topology::Triangles, vec![v, v, v], vec![0, 1, 2]);
        m.weld();
        assert_eq!(m.vertices.len(), 1);
        assert_eq!(m.indices, [0, 0, 0]);
    }
}
