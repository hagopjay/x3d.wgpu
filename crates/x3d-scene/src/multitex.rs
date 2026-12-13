//! `MultiTexture` (19775-1 18.4.3): several textures blended stage by stage, baked into one image at load.
//!
//! 🎨 Each stage takes **Arg1**, its own texture, and **Arg2**, what came before (the stages above it, or,
//! for the first, the material colour), and combines them by its `mode`: MODULATE multiplies, ADD adds,
//! REPLACE takes the texture, BLENDTEXTUREALPHA mixes by the texture's alpha, and so on. Most mode names
//! follow the Direct3D texture stages X3D took them from; where the spec's table is unclear we follow the
//! reading of Castle Game Engine's write-up (REPLACE = Arg1, SUBTRACT = Arg1 − Arg2, ADDSIGNED = Arg1 + Arg2 − ½).
//! A mode string may name the colour and the alpha modes apart: `"MODULATE / REPLACE"`.
//!
//! The renderer combines the stages per pixel, each through its own texture coordinates and transform (see
//! `scene.wgsl`, `multi_texture`), with the material's diffuse colour as the first stage's Arg2. [`composite`]
//! is the same arithmetic on the CPU, kept as the reference the shader is tested against.

use glam::Vec4;
use image::RgbaImage;

/// How one stage combines Arg1 (its texture) with Arg2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Modulate,
    Modulate2x,
    Modulate4x,
    Replace,
    SelectArg2,
    Add,
    AddSigned,
    AddSigned2x,
    AddSmooth,
    Subtract,
    BlendDiffuseAlpha,
    BlendTextureAlpha,
    BlendFactorAlpha,
    BlendCurrentAlpha,
    ModulateAlphaAddColor,
    ModulateInvAlphaAddColor,
    ModulateInvColorAddAlpha,
    DotProduct3,
    Off,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_uppercase().as_str() {
            "" | "MODULATE" => Self::Modulate,
            "MODULATE2X" => Self::Modulate2x,
            "MODULATE4X" => Self::Modulate4x,
            "REPLACE" | "SELECTARG1" => Self::Replace,
            "SELECTARG2" => Self::SelectArg2,
            "ADD" => Self::Add,
            "ADDSIGNED" => Self::AddSigned,
            "ADDSIGNED2X" => Self::AddSigned2x,
            "ADDSMOOTH" => Self::AddSmooth,
            "SUBTRACT" => Self::Subtract,
            "BLENDDIFFUSEALPHA" => Self::BlendDiffuseAlpha,
            "BLENDTEXTUREALPHA" => Self::BlendTextureAlpha,
            "BLENDFACTORALPHA" => Self::BlendFactorAlpha,
            "BLENDCURRENTALPHA" => Self::BlendCurrentAlpha,
            "MODULATEALPHA_ADDCOLOR" => Self::ModulateAlphaAddColor,
            "MODULATEINVALPHA_ADDCOLOR" => Self::ModulateInvAlphaAddColor,
            "MODULATEINVCOLOR_ADDALPHA" => Self::ModulateInvColorAddAlpha,
            "DOTPRODUCT3" => Self::DotProduct3,
            "OFF" => Self::Off,
            _ => return None,
        })
    }

    /// Adds light rather than filtering it (how a cube-map stage is drawn: added, or multiplied).
    pub fn adds(self) -> bool {
        matches!(
            self,
            Self::Add
                | Self::AddSigned
                | Self::AddSigned2x
                | Self::AddSmooth
                | Self::ModulateAlphaAddColor
                | Self::ModulateInvAlphaAddColor
                | Self::ModulateInvColorAddAlpha
        )
    }
}

/// One stage: (colour mode, alpha mode), Arg2 from the `FACTOR` constant, and `COMPLEMENT` / `ALPHAREPLICATE`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stage {
    pub rgb: Mode,
    pub alpha: Mode,
    pub factor_source: bool,
    /// `source` DIFFUSE or SPECULAR: Arg2 is the material's diffuse (or specular) colour, not what came before.
    pub diffuse_source: bool,
    pub specular_source: bool,
    pub complement: bool,
    pub alpha_replicate: bool,
}

impl Stage {
    /// Stage `i` from the MultiTexture's `mode`, `source` and `function` lists. `None`: an unknown mode name.
    pub fn of(modes: &[String], sources: &[String], functions: &[String], i: usize) -> Option<Self> {
        let pick = |v: &[String]| v.get(i).cloned().unwrap_or_default();
        let mode = pick(modes);
        let mut parts = mode.split([',', '/']);
        let rgb = Mode::parse(parts.next().unwrap_or(""))?;
        let alpha = match parts.next() {
            Some(a) => Mode::parse(a)?,
            None => rgb,
        };
        let source = pick(sources).to_ascii_uppercase();
        let function = pick(functions).to_ascii_uppercase();
        Some(Self {
            rgb,
            alpha,
            factor_source: source.contains("FACTOR"),
            diffuse_source: source.contains("DIFFUSE"),
            specular_source: source.contains("SPECULAR"),
            complement: function.contains("COMPLEMENT"),
            alpha_replicate: function.contains("ALPHAREPLICATE"),
        })
    }
}

/// Combine `a1` (the texture) with `a2` (what came before) by `mode`, one channel set at a time.
/// `factor`: the MultiTexture's (color, alpha).
fn combine(mode: Mode, a1: Vec4, a2: Vec4, factor: Vec4) -> Vec4 {
    let mix = |f: f32| a1 * f + a2 * (1.0 - f);
    match mode {
        Mode::Modulate => a1 * a2,
        Mode::Modulate2x => a1 * a2 * 2.0,
        Mode::Modulate4x => a1 * a2 * 4.0,
        Mode::Replace => a1,
        Mode::SelectArg2 => a2,
        Mode::Add => a1 + a2,
        Mode::AddSigned => a1 + a2 - Vec4::splat(0.5),
        Mode::AddSigned2x => (a1 + a2 - Vec4::splat(0.5)) * 2.0,
        Mode::AddSmooth => a1 + a2 - a1 * a2,
        Mode::Subtract => a1 - a2,
        // The material's alpha is 1 here (the shader applies the material after).
        Mode::BlendDiffuseAlpha => a1,
        Mode::BlendTextureAlpha => mix(a1.w),
        Mode::BlendFactorAlpha => mix(factor.w),
        Mode::BlendCurrentAlpha => mix(a2.w),
        Mode::ModulateAlphaAddColor => a1 + a2 * a1.w,
        Mode::ModulateInvAlphaAddColor => a1 + a2 * (1.0 - a1.w),
        Mode::ModulateInvColorAddAlpha => (Vec4::ONE - a1) * a2 + Vec4::splat(a1.w),
        Mode::DotProduct3 => {
            let d =
                ((a1.truncate() - glam::Vec3::splat(0.5)) * 2.0).dot((a2.truncate() - glam::Vec3::splat(0.5)) * 2.0);
            Vec4::splat(d)
        }
        Mode::Off => a2,
    }
}

/// Blend `stages` (each a texture and how it combines) into one image the size of the largest.
/// `factor`: the MultiTexture's `color` and `alpha`.
pub fn composite(stages: &[(&RgbaImage, Stage)], factor: Vec4) -> Option<RgbaImage> {
    let (w, h) =
        stages.iter().map(|(i, _)| (i.width(), i.height())).max_by_key(|&(w, h)| u64::from(w) * u64::from(h))?;
    let (w, h) = (w.clamp(1, 4096), h.clamp(1, 4096));
    let resized: Vec<std::borrow::Cow<'_, RgbaImage>> = stages
        .iter()
        .map(|(img, _)| {
            if img.dimensions() == (w, h) {
                std::borrow::Cow::Borrowed(*img)
            } else {
                std::borrow::Cow::Owned(image::imageops::resize(*img, w, h, image::imageops::FilterType::Triangle))
            }
        })
        .collect();
    let mut out = RgbaImage::new(w, h);
    for (x, y, px) in out.enumerate_pixels_mut() {
        let mut current = Vec4::ONE;
        for (img, (_, stage)) in resized.iter().zip(stages) {
            if stage.rgb == Mode::Off {
                continue;
            }
            let p = img.get_pixel(x, y).0;
            let mut a1 = Vec4::new(f32::from(p[0]), f32::from(p[1]), f32::from(p[2]), f32::from(p[3])) / 255.0;
            if stage.alpha_replicate {
                a1 = Vec4::splat(a1.w);
            }
            if stage.complement {
                a1 = (Vec4::ONE - a1).truncate().extend(a1.w);
            }
            let a2 = if stage.factor_source { factor } else { current };
            let rgb = combine(stage.rgb, a1, a2, factor);
            let alpha = if stage.rgb == Mode::DotProduct3 { a2.w } else { combine(stage.alpha, a1, a2, factor).w };
            current = rgb.truncate().extend(alpha).clamp(Vec4::ZERO, Vec4::ONE);
        }
        *px = image::Rgba((current * 255.0).round().to_array().map(|c| c as u8));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(c: [u8; 4]) -> RgbaImage {
        RgbaImage::from_pixel(2, 2, image::Rgba(c))
    }

    fn stage(mode: &str) -> Stage {
        Stage::of(&[mode.to_owned()], &[], &[], 0).unwrap()
    }

    #[test]
    fn modulate_multiplies_and_add_adds() {
        let (a, b) = (solid([255, 128, 0, 255]), solid([128, 128, 128, 255]));
        let out = composite(&[(&a, stage("MODULATE")), (&b, stage("MODULATE"))], Vec4::ONE).unwrap();
        assert_eq!(out.get_pixel(0, 0).0, [128, 64, 0, 255]);
        let out = composite(&[(&a, stage("MODULATE")), (&b, stage("ADD"))], Vec4::ONE).unwrap();
        assert_eq!(out.get_pixel(0, 0).0, [255, 255, 128, 255]);
    }

    #[test]
    fn replace_takes_the_texture_and_blend_mixes_by_its_alpha() {
        let (a, b) = (solid([255, 0, 0, 255]), solid([0, 0, 255, 64]));
        let out = composite(&[(&a, stage("MODULATE")), (&b, stage("REPLACE"))], Vec4::ONE).unwrap();
        assert_eq!(out.get_pixel(0, 0).0, [0, 0, 255, 64]);
        let out = composite(&[(&a, stage("MODULATE")), (&b, stage("BLENDTEXTUREALPHA"))], Vec4::ONE).unwrap();
        let p = out.get_pixel(0, 0).0;
        assert!(p[0] > 180 && p[2] > 50 && p[2] < 70, "{p:?}");
    }

    #[test]
    fn colour_and_alpha_modes_can_differ_and_stages_resize() {
        let a = RgbaImage::from_pixel(4, 4, image::Rgba([200, 200, 200, 255]));
        let b = solid([100, 100, 100, 50]);
        let s = Stage::of(&["MODULATE".into(), "SELECTARG2 / REPLACE".into()], &[], &[], 1).unwrap();
        let out = composite(&[(&a, stage("")), (&b, s)], Vec4::ONE).unwrap();
        assert_eq!(out.dimensions(), (4, 4));
        assert_eq!(out.get_pixel(1, 1).0, [200, 200, 200, 50]);
    }

    #[test]
    fn unknown_modes_are_refused() {
        assert!(Stage::of(&["BLEND_EVERYTHING".into()], &[], &[], 0).is_none());
        assert!(Mode::parse("add").is_some_and(Mode::adds));
    }
}
