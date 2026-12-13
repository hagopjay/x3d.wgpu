//! The bytes we hand the GPU, mirrored from `shaders/scene.wgsl`.
//!
//! 🎨 **Why everything is a `[f32; 4]`.** WGSL's uniform layout rules align
//! a `vec3f` to 16 bytes, so a Rust `[f32; 3]` followed by another field
//! would *not* line up with the shader. Packing data into `vec4`s (using the
//! spare `w` for a scalar) sidesteps the whole problem — and the `const`
//! assertions below catch any drift at compile time.
//!
//! 🦀 `bytemuck::Pod` promises "any bit pattern is valid and there is no
//! padding", so `bytemuck::bytes_of(&frame)` can safely view the struct as
//! `&[u8]` without copying or `unsafe`.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use x3d_scene::{Light, LightKind, Material};

/// Sun cascades (4) + spot/point shadow layers (16).
pub const MAX_SHADOW_MATS: usize = 20;
/// Shadow matrices before the local-light ones start.
pub const SUN_CASCADES_MAX: usize = 4;
pub const MAX_LIGHTS: usize = 16;
/// ClipPlanes a scene can have (more are left out, and reported).
pub const MAX_CLIP_PLANES: usize = 8;
/// X3D layers with their own camera and depth slice (layer 0 and up to 7 of a LayerSet).
pub const MAX_LAYERS: usize = 8;
/// TextureProjectors a frame shows (more are left out, and reported).
pub const MAX_PROJECTORS: usize = 4;
/// LocalFogs the frame holds (a draw names one in `khr[3]`; past these, a draw keeps the scene's Fog).
pub const MAX_LOCAL_FOGS: usize = 4;

/// One TextureProjector or TextureProjectorParallel, placed in the world (see `projectors.rs`).
/// A draw's `light_mask[3]` bit *i* says projector *i* reaches it.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuProjector {
    /// World → projector clip space (x, y in −1..1, z in 0..1).
    pub view_proj: [[f32; 4]; 4],
    /// Colour × intensity; w = 1 when on.
    pub color: [f32; 4],
    /// Where it stands; w = 0 perspective, 1 parallel.
    pub origin: [f32; 4],
    /// Which way it shines; w = shadowIntensity.
    pub direction: [f32; 4],
    /// x: its shadow matrix (−1 = it is not stopped by what it meets), y: its layer of the picture array.
    pub params: [f32; 4],
}
const _: () = assert!(size_of::<GpuProjector>() == 128);

/// One X3D layer's camera (see `x3d_scene::layering`): a draw's `light_mask[2]` says which.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuLayer {
    /// Its world → window clip space (its viewport's rectangle included). Unused for layer 0,
    /// which has `FrameUniform::view_proj`.
    pub view_proj: [[f32; 4]; 4],
    /// Its camera's position (xyz).
    pub eye: [f32; 4],
    /// Its slice of the depth range, `z' = x·z + y`, so later layers draw in front.
    pub depth: [f32; 4],
    /// Its viewport in window NDC: min x, min y, max x, max y (pixels outside are discarded).
    pub rect: [f32; 4],
    /// Its Fog: x = 0 none, 1 linear, 2 exponential; y = visibilityRange. And its colour.
    pub fog: [f32; 4],
    pub fog_color: [f32; 4],
}

impl GpuLayer {
    /// Layer 0 without a LayerSet: the whole depth range, the whole window, fogged.
    pub const PLAIN: Self = Self {
        view_proj: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        eye: [0.0; 4],
        depth: [1.0, 0.0, 1.0, 0.0],
        rect: [-1.0, -1.0, 1.0, 1.0],
        fog: [0.0; 4],
        fog_color: [0.0; 4],
    };
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuLight {
    pub color_intensity: [f32; 4],
    pub position_kind: [f32; 4],
    pub direction_ambient: [f32; 4],
    pub attenuation_radius: [f32; 4],
    pub spot: [f32; 4],
}
const _: () = assert!(size_of::<GpuLight>() == 80);

/// 🦀 `From` conversions make call sites read naturally: `GpuLight::from(&light)`
/// or `light.into()`.
impl From<&Light> for GpuLight {
    fn from(l: &Light) -> Self {
        let (kind, position, direction, attenuation, radius, beam, cut) = match l.kind {
            LightKind::Directional { direction } => (0.0, Vec3::ZERO, direction, Vec3::X, f32::MAX, 0.0, 0.0),
            LightKind::Point { location, attenuation, radius } => {
                (1.0, location, Vec3::NEG_Z, attenuation, radius, 0.0, 0.0)
            }
            LightKind::Spot { location, direction, attenuation, radius, beam_width, cut_off_angle } => {
                (2.0, location, direction, attenuation, radius, beam_width, cut_off_angle)
            }
        };
        Self {
            // A light that is off keeps its slot (draws' light masks index by
            // position) but contributes nothing.
            color_intensity: l.color.extend(if l.on { l.intensity } else { 0.0 }).into(),
            position_kind: position.extend(kind).into(),
            direction_ambient: direction
                .normalize_or(Vec3::NEG_Z)
                .extend(if l.on { l.ambient_intensity } else { 0.0 })
                .into(),
            attenuation_radius: attenuation.extend(radius).into(),
            // z/w (shadow matrix, intensity) are filled in by the renderer.
            spot: [beam, cut, -1.0, l.shadow_intensity],
        }
    }
}

/// Per-frame data: camera + lights. Bound at group 0.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FrameUniform {
    pub view_proj: [[f32; 4]; 4],
    pub view: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub params: [u32; 4],
    pub near_far: [f32; 4],
    /// Target width and height in pixels, then the line/point size multiplier.
    pub viewport: [f32; 4],
    /// x: sun light index (−1 = none), y: cascades, z: depth bias, w: sun shadowIntensity.
    pub shadow: [f32; 4],
    /// View-space distance where each cascade ends.
    pub cascade_far: [f32; 4],
    /// One texel of each cascade in world units (scales the normal offset).
    pub cascade_texel: [f32; 4],
    /// x: 1 / sun map size, y: 1 / local map size.
    pub shadow_maps: [f32; 4],
    /// 0–3: sun cascades; 4–19: spot (1 each) and point (6 each) layers.
    pub shadow_mats: [[[f32; 4]; 4]; MAX_SHADOW_MATS],
    /// EnvironmentLight: x = on (1/0), y = specular mip levels,
    /// z = 1 if diffuse is scaled by (1 − specular) (energy split), w unused.
    pub env: [f32; 4],
    /// EnvironmentLight color × intensity.
    pub env_color: [f32; 4],
    /// World → environment rotation (inverse of the node's `rotation`).
    pub env_rotation: [[f32; 4]; 4],
    /// Irradiance as 9 SH coefficients (rgb), cosine-convolved: E(n) = Σ cᵢ Yᵢ(n).
    pub env_sh: [[f32; 4]; 9],
    /// Fog: x = 0 none, 1 linear, 2 exponential; y = visibilityRange.
    pub fog: [f32; 4],
    pub fog_color: [f32; 4],
    pub lights: [GpuLight; MAX_LIGHTS],
    /// Clustered lighting: grid x, y, z and the extra light count (0 = none; see [`crate::cluster`]).
    pub clusters: [u32; 4],
    /// Near, far and ln(far / near) of the cluster depth slices.
    pub cluster_z: [f32; 4],
    /// X3D ClipPlanes in world space (a draw's `light_mask[1]` says which cut it).
    pub clip_planes: [[f32; 4]; MAX_CLIP_PLANES],
    /// X3D layers (see [`GpuLayer`]).
    pub layers: [GpuLayer; MAX_LAYERS],
    /// TextureProjectors (see [`GpuProjector`]).
    pub projectors: [GpuProjector; MAX_PROJECTORS],
    /// x: how many of `projectors` are in use.
    pub projector_count: [u32; 4],
    /// LocalFogs, two rows each: (type as `fog`, visibilityRange, 0, 0) and the colour.
    pub local_fogs: [[f32; 4]; 2 * MAX_LOCAL_FOGS],
}
const _: () = assert!(
    size_of::<FrameUniform>()
        == 64
            + 64
            + 16 * 4
            + 16 * 4
            + 64 * MAX_SHADOW_MATS
            + 16 * 2
            + 64
            + 16 * 9
            + 16 * 2
            + 80 * MAX_LIGHTS
            + 16 * 2
            + 16 * MAX_CLIP_PLANES
            + 144 * MAX_LAYERS
            + 128 * MAX_PROJECTORS
            + 16
            + 32 * MAX_LOCAL_FOGS
);

/// Per-draw data: matrices + material. Bound at group 1 with a dynamic offset.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DrawUniform {
    pub model: [[f32; 4]; 4],
    pub normal_matrix: [[f32; 4]; 4],
    pub texture_matrix: [[f32; 4]; 4],
    pub diffuse: [f32; 4],
    pub emissive: [f32; 4],
    pub specular: [f32; 4],
    pub pbr: [f32; 4],
    pub flags: [u32; 4],
    /// x: bit *i* set = scene light *i* reaches this draw (X3D light scoping).
    pub light_mask: [u32; 4],
    /// x: line width / point size in pixels.
    pub line: [f32; 4],
    /// PhysicalMaterial glTF extensions: ior, clearcoat, clearcoat roughness; then the LocalFog this
    /// draw is in, + 1 (0 = the scene's Fog).
    pub khr: [f32; 4],
    /// KHR_materials_sheen: colour, roughness.
    pub sheen: [f32; 4],
}
// 48 per batch must fit the 16 KiB uniform binding of downlevel (WebGL2-class) GPUs.
const _: () = assert!(size_of::<DrawUniform>() == 64 * 3 + 16 * 9);
const _: () = assert!(48 * size_of::<DrawUniform>() <= 16384);

/// Bits in `flags.w`: which texture slots hold a real texture.
pub mod texture_bits {
    pub const BASE: u32 = 1;
    pub const NORMAL: u32 = 2;
    pub const METAL_ROUGH: u32 = 4;
    pub const OCCLUSION: u32 = 8;
    pub const EMISSIVE: u32 = 16;
    /// A cube map the surface reflects (multiplied into the base colour)…
    pub const REFLECTION: u32 = 32;
    /// …or added to it.
    pub const REFLECT_ADD: u32 = 64;
    /// A 3D texture (group 2 binding 7) stands in for the base colour texture.
    pub const VOLUME: u32 = 128;
    /// A MultiTexture (group 2 bindings 8 and 9): the shader combines its stages in place of the base texture.
    pub const MULTI: u32 = 256;
}

/// Bits in `light_mask[3]`.
pub mod draw_bits {
    /// Bits 0–3: TextureProjector *i* reaches this draw.
    pub const PROJECTORS: u32 = 0xF;
    /// Bits 8–10: FillProperties hatch style (0 = no hatching).
    pub const HATCH_SHIFT: u32 = 8;
    /// Bit 11: FillProperties `filled` FALSE (only the hatch lines are drawn).
    pub const UNFILLED: u32 = 1 << 11;
    /// Bits 12–29: the hatch colour, 6 bits each of red, green and blue (red lowest).
    pub const HATCH_COLOR_SHIFT: u32 = 12;
}

impl DrawUniform {
    /// `textures`: bits from [`texture_bits`] for the slots that loaded.
    pub fn new(model: Mat4, material: &Material, vertex_colors: bool, textures: u32, light_mask: u32) -> Self {
        // 🎨 Normals must be transformed by the inverse-transpose of the
        // model matrix, or non-uniform scale bends them the wrong way.
        let normal_matrix = model.inverse().transpose();
        let pbr = material
            .pbr
            .map_or([0.0, 1.0, 1.0, 1.0], |p| [p.metallic, p.roughness, p.occlusion_strength, p.normal_scale]);
        // A PhysicalMaterial has no Blinn-Phong specular: the slot carries KHR_materials_specular instead.
        let specular = match &material.pbr {
            Some(p) => p.specular_color.extend(p.specular).into(),
            None => material.specular.extend(material.shininess).into(),
        };
        let (khr, sheen) = material.pbr.map_or(([1.5, 0.0, 0.0, 0.0], [0.0; 4]), |p| {
            ([p.ior, p.clearcoat, p.clearcoat_roughness, 0.0], p.sheen_color.extend(p.sheen_roughness).into())
        });
        // FillProperties in spare bits: the draw uniform has no room for another vec4 (see the asserts above).
        let fill_bits = material.fill.map_or(0, |f| {
            let style = if f.hatched && (1..=6).contains(&f.hatch_style) { u32::from(f.hatch_style) } else { 0 };
            let c = (f.hatch_color.clamp(Vec3::ZERO, Vec3::ONE) * 63.0).round();
            let rgb = c.x as u32 | (c.y as u32) << 6 | (c.z as u32) << 12;
            let unfilled = if f.filled { 0 } else { draw_bits::UNFILLED };
            style << draw_bits::HATCH_SHIFT | unfilled | rgb << draw_bits::HATCH_COLOR_SHIFT
        });
        // TwoSidedMaterial's back, when it differs: two 10-bit values per spare float (exact integers below
        // 2^20), in `sheen` and `line.zw`, which only PhysicalMaterial and line widths use. flags.z = 2.
        let mut sheen = sheen;
        let mut line = [material.line_width, 0.0, 0.0, 0.0];
        let mut kind = u32::from(material.pbr.is_some());
        if let (None, Some(b)) = (&material.pbr, material.back.filter(|b| b.separate)) {
            let q = |x: f32| (x.clamp(0.0, 1.0) * 1023.0).round();
            let two = |a: f32, b: f32| q(a) + q(b) * 1024.0;
            sheen = [
                two(b.diffuse.x, b.diffuse.y),
                two(b.diffuse.z, 1.0 - b.transparency),
                two(b.emissive.x, b.emissive.y),
                two(b.emissive.z, b.ambient_intensity),
            ];
            line[2] = two(b.specular.x, b.specular.y);
            line[3] = two(b.specular.z, b.shininess);
            kind = 2;
        }
        Self {
            model: model.to_cols_array_2d(),
            normal_matrix: normal_matrix.to_cols_array_2d(),
            texture_matrix: material.texture_matrix.to_cols_array_2d(),
            diffuse: material.diffuse.extend(1.0 - material.transparency).into(),
            emissive: material.emissive.extend(material.ambient_intensity).into(),
            specular,
            pbr,
            // x: bit 0 unlit; bits 8–9 the alpha mode (0 AUTO, 1 OPAQUE, 2 MASK, 3 BLEND); bits 16–23
            // alphaCutoff × 255.
            flags: [
                u32::from(material.unlit)
                    | (material.alpha_mode as u32) << 8
                    | ((material.alpha_cutoff.clamp(0.0, 1.0) * 255.0).round() as u32) << 16,
                u32::from(vertex_colors),
                kind,
                textures,
            ],
            light_mask: [light_mask, 0, 0, fill_bits],
            line,
            khr,
            sheen,
        }
    }
}

/// TextureCoordinateGenerator: the mode in `flags.y` bits 4–7, its parameters in lanes only PhysicalMaterial
/// reads (`pbr.xyz`, `khr.xyz`). Under a PhysicalMaterial bit 8 says the parameters are its defaults.
pub fn set_texgen(u: &mut DrawUniform, g: &x3d_scene::scene::TexGen, physical: bool) {
    u.flags[1] |= (g.mode as u32) << 4;
    if physical {
        u.flags[1] |= 1 << 8;
    } else {
        let p = g.parameter;
        u.pbr[0] = p[0];
        u.pbr[1] = p[1];
        u.pbr[2] = p[2];
        u.khr[0] = p[3];
        u.khr[1] = p[4];
        u.khr[2] = p[5];
    }
}

/// MultiTextureCoordinate: sets 2–4's generator modes in `flags.y` bits 12–23 (4 bits each, 0 = the
/// coordinates as given) and the number of sets − 1 in bits 24–25. Their parameters are set 1's (see
/// [`set_texgen`]), or the defaults.
pub fn set_texcoord_sets(u: &mut DrawUniform, mesh: &x3d_scene::Mesh) {
    for (i, m) in mesh.set_texgen.iter().enumerate() {
        if let Some(m) = m {
            u.flags[1] |= (*m as u32) << (12 + 4 * i);
        }
    }
    if mesh.texgen.is_none() && mesh.set_texgen.iter().any(Option::is_some) {
        u.flags[1] |= 1 << 8; // no parameters were given for set 1: the defaults
    }
    u.flags[1] |= u32::from(mesh.texcoord_sets.clamp(1, 4) - 1) << 24;
}

#[cfg(test)]
mod fill_tests {
    use super::*;

    #[test]
    fn fill_properties_pack_above_the_projector_bits() {
        let mut m = Material::default();
        assert_eq!(DrawUniform::new(Mat4::IDENTITY, &m, false, 0, 0).light_mask[3], 0);
        m.fill = Some(x3d_scene::scene::FillStyle {
            filled: false,
            hatched: true,
            hatch_color: Vec3::new(1.0, 0.0, 0.5),
            hatch_style: 6,
        });
        let bits = DrawUniform::new(Mat4::IDENTITY, &m, false, 0, 0).light_mask[3];
        assert_eq!(bits & draw_bits::PROJECTORS, 0);
        assert_eq!(bits >> draw_bits::HATCH_SHIFT & 7, 6);
        assert_ne!(bits & draw_bits::UNFILLED, 0);
        let c = bits >> draw_bits::HATCH_COLOR_SHIFT;
        assert_eq!((c & 63, c >> 6 & 63, c >> 12 & 63), (63, 0, 32));
        // Not hatched, or a style past 6: no lines (an unfilled one then draws nothing).
        m.fill.as_mut().unwrap().hatch_style = 9;
        let bits = DrawUniform::new(Mat4::IDENTITY, &m, false, 0, 0).light_mask[3];
        assert_eq!(bits >> draw_bits::HATCH_SHIFT & 7, 0);
    }
}
