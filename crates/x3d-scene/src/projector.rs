//! X3D 4 Texture projection (19775-1 component 43): `TextureProjector` and `TextureProjectorParallel`.
//!
//! 🎨 **A slide projector in the scene.** A projector is a camera that shines its texture forward:
//! every surface inside its viewing volume, and facing it, takes the picture's colour there. A
//! `TextureProjector` has a perspective volume (a cone, `fieldOfView` wide); a
//! `TextureProjectorParallel` throws the picture straight along `direction` through the rectangle
//! `fieldOfView` = (minX, minY, maxX, maxY). Like a light, it reaches everything (`global` TRUE) or
//! only its own group, and it is turned on and off with `on`.
//!
//! The standard does not say how the picture meets the surface's own colour. This follows X_ITE:
//! the shaded colour is *multiplied* by `texture × color × intensity`, so outside the volume nothing
//! changes. With `shadows` TRUE (and shadows on in the renderer) a depth map taken from the
//! projector stops the picture at the first surface it meets: the shadow-map path of spot lights.
//!
//! Errata, as X_ITE reads them: `upVector` defaults to 0 1 0 (the standard's 0 0 1 is parallel to
//! the default `direction`, which leaves the roll undefined); a `nearDistance` or `farDistance` of
//! −1 means "as near / far as the scene needs".

use glam::{Mat4, Vec3, Vec4};

use crate::scene::TextureRef;

/// The node names this module reads.
pub const PROJECTORS: &[&str] = &["TextureProjector", "TextureProjectorParallel"];

/// The shape of a projector's volume.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Volume {
    /// `TextureProjector`: the field of view (radians) across the picture's smaller side.
    Perspective { field_of_view: f32 },
    /// `TextureProjectorParallel`: minX, minY, maxX, maxY in the projector's own plane.
    Parallel { rect: Vec4 },
}

/// One projector, in the space of its transform node (the renderer places it every frame).
#[derive(Debug, Clone, PartialEq)]
pub struct Projector {
    pub volume: Volume,
    pub location: Vec3,
    pub direction: Vec3,
    pub up: Vec3,
    /// −1: as near as the scene needs.
    pub near: f32,
    /// −1: as far as the scene needs.
    pub far: f32,
    pub color: Vec3,
    pub intensity: f32,
    pub ambient_intensity: f32,
    pub on: bool,
    /// `global` FALSE: only draws inside this light scope (as for a scoped light).
    pub scope: Option<u32>,
    pub shadows: bool,
    pub shadow_intensity: f32,
    /// The picture; `None` (no texture, or one that is not 2D) projects nothing.
    pub texture: Option<TextureRef>,
    /// The transform node it sits under.
    pub node: u32,
    /// Its layer: it reaches only that layer's draws.
    pub layer: u32,
}

impl Default for Projector {
    fn default() -> Self {
        Self {
            volume: Volume::Perspective { field_of_view: std::f32::consts::FRAC_PI_4 },
            location: Vec3::ZERO,
            direction: Vec3::Z,
            up: Vec3::Y,
            near: -1.0,
            far: -1.0,
            color: Vec3::ONE,
            intensity: 1.0,
            ambient_intensity: 0.0,
            on: true,
            scope: None,
            shadows: false,
            shadow_intensity: 1.0,
            texture: None,
            node: 0,
            layer: 0,
        }
    }
}

impl Projector {
    /// Does it reach a draw inside these light scopes?
    pub fn reaches(&self, scopes: &[u32]) -> bool {
        self.scope.is_none_or(|s| scopes.contains(&s))
    }

    /// Where it stands and which way it looks, placed by its node's local → world matrix `m`.
    pub fn placed(&self, m: Mat4) -> (Vec3, Vec3, Vec3) {
        let eye = m.transform_point3(self.location);
        let dir = m.transform_vector3(self.direction).normalize_or(Vec3::NEG_Z);
        let mut up = m.transform_vector3(self.up).normalize_or(Vec3::Y);
        if up.cross(dir).length_squared() < 1e-6 {
            // An up along the direction leaves the roll open: pick one.
            up = if dir.y.abs() < 0.99 { Vec3::Y } else { Vec3::Z };
        }
        (eye, dir, up)
    }

    /// World → projector clip space (wgpu's: x, y in −1..1, z in 0..1), as the shadow maps use.
    /// `m` places it; `aspect` is the picture's width / height; `scene` bounds the near and far
    /// planes left at −1 (its centre and radius).
    pub fn view_proj(&self, m: Mat4, aspect: f32, scene: (Vec3, f32)) -> Mat4 {
        let (eye, dir, up) = self.placed(m);
        let (centre, radius) = (scene.0, scene.1.max(1e-3));
        let reach = eye.distance(centre) + radius;
        let view = glam::camera::rh::view::look_at_mat4(eye, eye + dir, up);
        match self.volume {
            Volume::Perspective { field_of_view } => {
                let near = if self.near > 0.0 { self.near } else { (radius * 0.002).max(0.01) };
                let far = if self.far > near { self.far } else { reach.max(near * 10.0) };
                let aspect = aspect.max(1e-3);
                let fov = field_of_view.clamp(1e-3, std::f32::consts::PI - 1e-3);
                // X3D's field of view spans the smaller side of the picture.
                let fov_y = if aspect >= 1.0 { fov } else { 2.0 * ((fov * 0.5).tan() / aspect).atan() };
                glam::camera::rh::proj::directx::perspective(fov_y, aspect, near, far) * view
            }
            Volume::Parallel { rect } => {
                let near = if self.near > 0.0 { self.near } else { 0.0 };
                let far = if self.far > near { self.far } else { reach.max(near + 1e-3) };
                let (x0, x1) = if rect.x < rect.z { (rect.x, rect.z) } else { (-1.0, 1.0) };
                let (y0, y1) = if rect.y < rect.w { (rect.y, rect.w) } else { (-1.0, 1.0) };
                glam::camera::rh::proj::directx::orthographic(x0, x1, y0, y1, near, far) * view
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(m: Mat4, p: Vec3) -> Vec3 {
        m.project_point3(p)
    }

    #[test]
    fn a_perspective_projector_sees_what_is_in_front() {
        let p = Projector { location: Vec3::new(0.0, 0.0, 5.0), direction: Vec3::NEG_Z, ..Default::default() };
        let m = p.view_proj(Mat4::IDENTITY, 1.0, (Vec3::ZERO, 2.0));
        let c = clip(m, Vec3::ZERO);
        assert!(c.x.abs() < 1e-5 && c.y.abs() < 1e-5 && (0.0..1.0).contains(&c.z), "{c}");
        // 45° across: a point 1 unit off-axis at distance 5 is inside, 3 units is outside.
        assert!(clip(m, Vec3::new(1.0, 0.0, 0.0)).x.abs() < 1.0);
        assert!(clip(m, Vec3::new(3.0, 0.0, 0.0)).x.abs() > 1.0);
        // Up is +Y: a point above lands at the top (ndc y > 0).
        assert!(clip(m, Vec3::new(0.0, 0.5, 0.0)).y > 0.0);
    }

    #[test]
    fn a_wide_picture_keeps_the_field_of_view_on_its_height() {
        let p = Projector { location: Vec3::new(0.0, 0.0, 1.0), direction: Vec3::NEG_Z, ..Default::default() };
        let square = p.view_proj(Mat4::IDENTITY, 1.0, (Vec3::ZERO, 1.0));
        let wide = p.view_proj(Mat4::IDENTITY, 2.0, (Vec3::ZERO, 1.0));
        let q = Vec3::new(0.0, 0.3, 0.0);
        assert!((clip(square, q).y - clip(wide, q).y).abs() < 1e-5, "same vertical extent");
        let r = Vec3::new(0.3, 0.0, 0.0);
        assert!((clip(wide, r).x - clip(square, r).x * 0.5).abs() < 1e-5, "twice as wide");
    }

    #[test]
    fn a_parallel_projector_maps_its_rectangle() {
        let p = Projector {
            volume: Volume::Parallel { rect: Vec4::new(-2.0, -1.0, 2.0, 1.0) },
            location: Vec3::new(0.0, 10.0, 0.0),
            direction: Vec3::NEG_Y,
            up: Vec3::NEG_Z,
            ..Default::default()
        };
        let m = p.view_proj(Mat4::IDENTITY, 1.0, (Vec3::ZERO, 3.0));
        let c = clip(m, Vec3::new(2.0, 0.0, -1.0));
        assert!((c.x - 1.0).abs() < 1e-5 && (c.y - 1.0).abs() < 1e-5, "corner (maxX, maxY): {c}");
        assert!((0.0..=1.0).contains(&c.z));
    }

    #[test]
    fn an_up_along_the_direction_still_gives_a_projection() {
        // The standard's defaults: direction 0 0 1, upVector 0 0 1.
        let p = Projector { up: Vec3::Z, ..Default::default() };
        let m = p.view_proj(Mat4::IDENTITY, 1.0, (Vec3::new(0.0, 0.0, 5.0), 1.0));
        assert!(m.is_finite());
        assert!(clip(m, Vec3::new(0.0, 0.0, 5.0)).x.abs() < 1e-4);
    }

    #[test]
    fn scoping_matches_lights() {
        let p = Projector { scope: Some(3), ..Default::default() };
        assert!(p.reaches(&[1, 3]) && !p.reaches(&[1]));
        assert!(Projector::default().reaches(&[]));
    }
}
