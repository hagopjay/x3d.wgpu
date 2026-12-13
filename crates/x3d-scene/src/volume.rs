//! X3D Volume Rendering component: VolumeData, SegmentedVolumeData and IsoSurfaceVolumeData with
//! their render styles, reduced to what a GPU ray-marcher needs (drawn by `x3d-render`'s `volume.rs`).
//!
//! A volume fills a box of `dimensions` centred on its Transform's origin. Its voxels are a
//! [`crate::texture3d::Texture3D`] in [`crate::Scene::textures_3d`]. Styles become a flat list of
//! [`StyleOp`]s; a [`Volume`] names, per segment or per iso surface, the run of ops that shade it
//! (a ComposedVolumeStyle is a run of several, applied in order).

use glam::{Vec3, Vec4};

/// The node names this module handles (data nodes and styles).
pub const VOLUME_NODES: &[&str] = &[
    "VolumeData",
    "SegmentedVolumeData",
    "IsoSurfaceVolumeData",
    "OpacityMapVolumeStyle",
    "BoundaryEnhancementVolumeStyle",
    "EdgeEnhancementVolumeStyle",
    "SilhouetteEnhancementVolumeStyle",
    "ToneMappedVolumeStyle",
    "CartoonVolumeStyle",
    "ShadedVolumeStyle",
    "ProjectionVolumeStyle",
    "ComposedVolumeStyle",
    "BlendedVolumeStyle",
];

/// Most ops, and most runs (segments or iso surfaces), one volume keeps.
pub const MAX_OPS: usize = 16;
pub const MAX_RUNS: usize = 8;

/// ProjectionVolumeStyle `type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projection {
    Max,
    Min,
    Average,
}

/// BlendedVolumeStyle `weightFunction1/2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Weight {
    Constant,
    Alpha0,
    Alpha1,
    OneMinusAlpha0,
    OneMinusAlpha1,
    /// `TABLE`: read from a weight transfer function (here: the constant, reported).
    Table,
}

impl Weight {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "CONSTANT" => Self::Constant,
            "ALPHA0" => Self::Alpha0,
            "ALPHA1" => Self::Alpha1,
            "ONE_MINUS_ALPHA0" => Self::OneMinusAlpha0,
            "ONE_MINUS_ALPHA1" => Self::OneMinusAlpha1,
            "TABLE" => Self::Table,
            _ => return None,
        })
    }

    /// The code the shader switches on.
    pub fn code(self) -> u32 {
        match self {
            Self::Constant | Self::Table => 0,
            Self::Alpha0 => 1,
            Self::Alpha1 => 2,
            Self::OneMinusAlpha0 => 3,
            Self::OneMinusAlpha1 => 4,
        }
    }
}

/// One step of shading a sample: what a render style does to the colour it is handed.
#[derive(Debug, Clone, PartialEq)]
pub enum StyleOp {
    /// OpacityMapVolumeStyle: the voxel through `transfer` (a 2D texture: s = intensity, t = gradient
    /// magnitude), or as it is (grey voxels: the intensity is the opacity too).
    OpacityMap { transfer: bool },
    /// `alpha *= retained + boundary * |∇|^factor`.
    Boundary { retained: f32, boundary: f32, factor: f32 },
    /// Where the surface turns away from the viewer by more than 90° − `threshold`, towards `color`.
    Edge { color: Vec4, threshold: f32 },
    /// `alpha *= retained + boundary * (1 − |n·v|)^sharpness`.
    Silhouette { retained: f32, boundary: f32, sharpness: f32 },
    /// Gooch shading: from `cool` (facing away from the light) to `warm`.
    Tone { cool: Vec4, warm: Vec4 },
    /// `steps` bands from `orthogonal` (edge-on) to `parallel` (facing the viewer).
    Cartoon { orthogonal: Vec4, parallel: Vec4, steps: u32 },
    /// Phong-lit by the volume's light (`lighting` false: the material colours only).
    Shaded { lighting: bool, diffuse: Vec3, specular: Vec3, emissive: Vec3, shininess: f32, alpha: f32, material: bool },
    /// Mix in a second volume: `c0 * w1 + c1 * w2`, clamped (`voxels` = the second texture).
    Blended { voxels: u32, weights: [f32; 2], functions: [Weight; 2] },
}

/// What the rays gather.
#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    /// VolumeData: every sample shaded by run 0 and composited front to back.
    Plain,
    /// SegmentedVolumeData: run `i` shades segment `i` (the id voxel's first component × 255);
    /// a disabled segment, or one past the runs, is not drawn.
    Segmented { ids: Option<u32>, enabled: Vec<bool> },
    /// IsoSurfaceVolumeData: only where the intensity crosses one of `values` (± `tolerance`);
    /// surface `i` is shaded by run `min(i, runs − 1)`.
    Iso { values: Vec<f32>, tolerance: f32 },
    /// A ProjectionVolumeStyle (as the only style of a VolumeData): one value per ray.
    Projection { mode: Projection, threshold: f32 },
}

/// One volume to ray-march.
#[derive(Debug, Clone, PartialEq)]
pub struct Volume {
    /// The transform node it hangs from.
    pub node: u32,
    pub layer: u32,
    /// The box it fills, centred on the origin.
    pub dimensions: Vec3,
    /// Index into [`crate::Scene::textures_3d`].
    pub voxels: u32,
    pub kind: Kind,
    pub ops: Vec<StyleOp>,
    /// (first op, op count) per segment or iso surface; run 0 for a plain volume.
    pub runs: Vec<(u32, u32)>,
    /// The OpacityMap transfer function, if any (one per volume).
    pub transfer: Option<crate::TextureRef>,
    /// For logs: node name and DEF.
    pub label: String,
}

impl Volume {
    /// The box in its own space.
    pub fn bounds(&self) -> crate::scene::Aabb {
        let h = self.dimensions * 0.5;
        crate::scene::Aabb { min: -h, max: h }
    }
}

/// Iso values from `surfaceValues` and `contourStepSize`: with one value and a step, the value
/// and every step from it that stays inside 0..1 (X3D 19775-1, 41.4.4).
pub fn iso_values(values: &[f32], step: f32) -> Vec<f32> {
    let mut out: Vec<f32> = values.to_vec();
    if values.len() == 1 && step > 1e-4 {
        let v = values[0];
        let mut k = 1;
        // Steps past a whole 0..1 apart can't land in it: at most 1 / step of them.
        while out.len() < MAX_RUNS && k as f32 * step <= 1.0 {
            for x in [v - k as f32 * step, v + k as f32 * step] {
                if (0.0..=1.0).contains(&x) && out.len() < MAX_RUNS {
                    out.push(x);
                }
            }
            k += 1;
        }
    }
    out.truncate(MAX_RUNS);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contour_steps() {
        assert_eq!(iso_values(&[0.5], 0.0), vec![0.5]);
        assert_eq!(iso_values(&[0.5], 0.25), vec![0.5, 0.25, 0.75, 0.0, 1.0]);
        assert_eq!(iso_values(&[0.2, 0.6], 0.1), vec![0.2, 0.6], "a step only spreads a single value");
        assert_eq!(iso_values(&[0.5], 0.01).len(), MAX_RUNS);
        assert_eq!(iso_values(&[1e30], 1e-3), vec![1e30], "a value far outside ends at once");
    }

    #[test]
    fn weights() {
        assert_eq!(Weight::parse("ONE_MINUS_ALPHA1").map(Weight::code), Some(4));
        assert_eq!(Weight::parse("TABLE").map(Weight::code), Some(0));
        assert_eq!(Weight::parse("x"), None);
    }
}
