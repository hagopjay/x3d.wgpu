//! An orbit camera: it circles a target point, like X3D's EXAMINE mode.
//!
//! 🎨 **The matrices**
//! - *View*: world → camera space (camera at the origin, looking down −Z).
//! - *Projection*: camera space → clip space (perspective divide makes far
//!   things small).
//!
//! 🎨 **Which projection?** wgpu always uses WebGPU's normalized device
//! coordinates — **Y up, depth 0..1** — whatever API runs underneath. In
//! glam's naming that is `proj::directx` (Y up, Z 0..1), *not*
//! `proj::vulkan` (Y down), even though we run on Vulkan: wgpu flips the
//! viewport for us. `proj::opengl` would waste half the depth range (Z −1..1).

use glam::camera::rh::{proj::directx, view};
use glam::{Mat4, Vec3};
use x3d_scene::{Aabb, Viewpoint};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub distance: f32,
    /// Radians around +Y; 0 looks down −Z (X3D's default view).
    pub yaw: f32,
    /// Radians up from the horizon.
    pub pitch: f32,
    /// Radians the picture is turned about the line of sight, as a Viewpoint's orientation can ask.
    /// Orbiting keeps it; walking and view rigs start upright.
    pub roll: f32,
    /// X3D field of view: applies to the *smaller* screen dimension.
    pub field_of_view: f32,
    /// Size of the scene, for near/far planes and pan/zoom speed.
    pub scene_radius: f32,
    /// An OrthoViewpoint's box (min x, min y, max x, max y): a parallel projection, which zooming
    /// (`distance`) scales from `ortho_distance`.
    pub ortho: Option<[f32; 4]>,
    pub ortho_distance: f32,
}

impl OrbitCamera {
    /// Frame a bounding box from the front, like X3D's default view.
    pub fn framing(bounds: Aabb) -> Self {
        let (center, radius) = if bounds.is_empty() {
            (Vec3::ZERO, 1.0)
        } else {
            (bounds.center(), (bounds.size().length() * 0.5).max(1e-3))
        };
        let fov = std::f32::consts::FRAC_PI_4;
        Self {
            target: center,
            distance: radius / (fov * 0.5).sin() * 1.1,
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
            field_of_view: fov,
            scene_radius: radius,
            ortho: None,
            ortho_distance: 1.0,
        }
    }

    /// Start from an X3D Viewpoint. We orbit around its centerOfRotation if
    /// that lies in front of the camera, else around the scene's centre.
    /// (Roll around the view axis is dropped: an orbit camera keeps +Y up.)
    pub fn from_viewpoint(vp: &Viewpoint, bounds: Aabb) -> Self {
        let mut cam = Self::aimed_at(vp, bounds);
        // Yaw and pitch only aim the camera. What is left of the orientation is its roll: the angle about
        // the line of sight from the level camera's up vector to the Viewpoint's.
        let (level, asked, forward) = (cam.up(), vp.up(), cam.forward());
        cam.roll = level.cross(asked).dot(forward).atan2(level.dot(asked));
        cam.ortho = vp.ortho;
        cam.ortho_distance = cam.distance.max(1e-6);
        cam
    }

    fn aimed_at(vp: &Viewpoint, bounds: Aabb) -> Self {
        let mut cam = Self::framing(bounds);
        let forward = vp.forward();
        let pick = |p: Vec3| (p - vp.position).dot(forward);
        let mut along = pick(vp.center_of_rotation);
        if along < cam.scene_radius * 0.05 && !bounds.is_empty() {
            along = pick(bounds.center());
        }
        if along <= 1e-3 {
            along = cam.scene_radius.max(1.0);
        }
        let back = -forward; // from target towards the eye
        cam.target = vp.position + forward * along;
        cam.distance = along;
        // 🎨 Looking (almost) straight up or down, the view direction has no
        // usable heading: atan2 of two near-zero numbers flips by π with the
        // last bit of rounding (`1 0 0 -1.5708` is 3.7e-6 rad past the pole),
        // mirroring the picture. There the heading comes from the Viewpoint's
        // up vector, which X3D uses to orient the image.
        // The pitch then stays 1 mrad off the pole: at exactly ±π/2 the f32
        // cos(pitch) is ±4e-8 and would pick the side again.
        if back.x.hypot(back.z) > 1e-2 {
            cam.yaw = back.x.atan2(back.z);
        } else {
            let up = vp.up() * -back.y.signum();
            cam.yaw = up.x.atan2(up.z);
            const OFF_POLE: f32 = std::f32::consts::FRAC_PI_2 - 1e-3;
            cam.pitch = back.y.clamp(-1.0, 1.0).asin().clamp(-OFF_POLE, OFF_POLE);
            cam.field_of_view = vp.field_of_view;
            return cam;
        }
        cam.pitch = back.y.clamp(-1.0, 1.0).asin();
        cam.field_of_view = vp.field_of_view;
        cam
    }

    /// A camera at `eye` looking along `orientation` (roll dropped), orbiting `distance` ahead, with the
    /// lens and scene size of `like`: what a view rig's transition looks like.
    pub fn posed(eye: Vec3, orientation: glam::Quat, distance: f32, like: &Self) -> Self {
        let forward = (orientation * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z);
        let back = -forward;
        let distance = distance.max(1e-3);
        Self {
            target: eye + forward * distance,
            distance,
            yaw: back.x.atan2(back.z),
            pitch: back.y.clamp(-1.0, 1.0).asin(),
            roll: 0.0,
            ..*like
        }
    }

    pub fn eye(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        self.target + Vec3::new(cp * sy, sp, cp * cy) * self.distance
    }

    pub fn forward(&self) -> Vec3 {
        (self.target - self.eye()).normalize_or(Vec3::NEG_Z)
    }

    /// The direction that is up in the picture: level with the horizon, then turned by `roll`.
    pub fn up(&self) -> Vec3 {
        let forward = self.forward();
        let level = forward.cross(Vec3::Y).normalize_or(Vec3::X).cross(forward);
        glam::Quat::from_axis_angle(forward, self.roll) * level
    }

    pub fn view(&self) -> Mat4 {
        view::look_at_mat4(self.eye(), self.target, self.up())
    }

    /// Vertical field of view for this aspect ratio (width / height).
    pub fn fov_y(&self, aspect: f32) -> f32 {
        if aspect >= 1.0 {
            self.field_of_view
        } else {
            // The field of view is horizontal on a tall screen.
            2.0 * ((self.field_of_view * 0.5).tan() / aspect).atan()
        }
    }

    pub fn near_far(&self) -> (f32, f32) {
        let r = self.scene_radius;
        let far = self.distance + r * 4.0;
        let near = (self.distance - r * 2.0).max(far * 1e-4);
        (near, far)
    }

    pub fn projection(&self, aspect: f32) -> Mat4 {
        let (near, far) = self.near_far();
        if let Some(fov) = self.ortho {
            // Parallel: the box widened to the screen, grown as the camera backs off.
            let (lo, hi) = x3d_scene::layering::ortho_box(fov, aspect);
            let s = self.distance / self.ortho_distance;
            let r = self.scene_radius * 4.0;
            return directx::orthographic(lo.x * s, hi.x * s, lo.y * s, hi.y * s, self.distance - r, far);
        }
        directx::perspective(self.fov_y(aspect), aspect, near, far)
    }

    /// Where this camera is and what it sees, for the scene's ProximitySensors and VisibilitySensors.
    pub fn viewer(&self, aspect: f32) -> x3d_scene::envsense::Viewer {
        let view = self.view();
        let (_, orientation, _) = view.inverse().to_scale_rotation_translation();
        x3d_scene::envsense::Viewer { position: self.eye(), orientation, view_proj: self.projection(aspect) * view }
    }

    /// The ray under a screen point, for picking: `ndc` is (−1, −1) at the bottom left to (1, 1) at the top
    /// right. Returns (origin, unit direction) in world space.
    pub fn ray(&self, ndc: glam::Vec2, aspect: f32) -> (Vec3, Vec3) {
        let inv = (self.projection(aspect) * self.view()).inverse();
        let near = inv.project_point3(ndc.extend(0.0));
        let far = inv.project_point3(ndc.extend(1.0));
        // Parallel rays start on the near plane; perspective ones at the eye.
        let origin = if self.ortho.is_some() { near } else { self.eye() };
        (origin, (far - near).normalize_or(self.forward()))
    }

    /// [`OrbitCamera::ray`] for pixel (`x`, `y`) of a `width` × `height` viewport (y down, as in a window).
    pub fn pixel_ray(&self, x: f32, y: f32, width: f32, height: f32) -> (Vec3, Vec3) {
        let ndc = glam::Vec2::new(2.0 * x / width.max(1.0) - 1.0, 1.0 - 2.0 * y / height.max(1.0));
        self.ray(ndc, width.max(1.0) / height.max(1.0))
    }

    // --- input -------------------------------------------------------------

    /// Drag to orbit. `dx`, `dy` in pixels.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.008;
        self.pitch = (self.pitch + dy * 0.008).clamp(-1.55, 1.55);
    }

    /// Drag to slide the target across the screen.
    pub fn pan(&mut self, dx: f32, dy: f32, viewport_height: f32) {
        let view = self.view();
        let right = view.row(0).truncate();
        let up = view.row(1).truncate();
        let per_pixel = 2.0 * self.distance * (self.field_of_view * 0.5).tan() / viewport_height.max(1.0);
        self.target += (-right * dx + up * dy) * per_pixel;
    }

    /// Scroll to dolly in and out (multiplicative, so it feels the same at any scale).
    pub fn zoom(&mut self, steps: f32) {
        self.distance = (self.distance * 0.9f32.powf(steps)).max(self.scene_radius * 1e-3);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_centre_ray_looks_forward_and_a_corner_ray_spreads_by_the_fov() {
        let cam = OrbitCamera::from_viewpoint(&Viewpoint::default(), Aabb::EMPTY);
        let (o, d) = cam.ray(glam::Vec2::ZERO, 1.0);
        assert!((o - cam.eye()).length() < 1e-4 && (d - cam.forward()).length() < 1e-4, "{o} {d}");
        let (_, top) = cam.pixel_ray(50.0, 0.0, 100.0, 100.0);
        let half = top.angle_between(cam.forward());
        assert!((half - cam.field_of_view * 0.5).abs() < 1e-3, "{half}");
    }

    #[test]
    fn default_viewpoint_round_trips() {
        let cam = OrbitCamera::from_viewpoint(&Viewpoint::default(), Aabb::EMPTY);
        assert!((cam.eye() - Vec3::new(0.0, 0.0, 10.0)).length() < 1e-4, "{}", cam.eye());
        assert!((cam.forward() - Vec3::NEG_Z).length() < 1e-5);
    }

    #[test]
    fn turned_viewpoint() {
        // Looking along −X from x = 5.
        let vp = Viewpoint {
            position: Vec3::new(5.0, 0.0, 0.0),
            orientation: glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            ..Default::default()
        };
        let cam = OrbitCamera::from_viewpoint(&vp, Aabb { min: Vec3::splat(-1.0), max: Vec3::ONE });
        assert!((cam.eye() - vp.position).length() < 1e-4);
        assert!((cam.forward() - Vec3::NEG_X).length() < 1e-4);
    }

    #[test]
    fn straight_down_keeps_the_viewpoints_up_whichever_side_of_the_pole() {
        // `-1.5708` (as written in files) is 3.7e-6 past −π/2, −π/2 + 1e-4 just
        // short of it: the same picture, with the Viewpoint's up (−Z) on top.
        use std::f64::consts::FRAC_PI_2;
        for angle in [-FRAC_PI_2 - 3.67e-6, -FRAC_PI_2 + 1e-4, -FRAC_PI_2] {
            let vp = Viewpoint {
                position: Vec3::new(0.0, 6.0, 0.0),
                orientation: glam::DQuat::from_axis_angle(glam::DVec3::X, angle).as_quat(),
                ..Default::default()
            };
            let cam = OrbitCamera::from_viewpoint(&vp, Aabb { min: Vec3::splat(-1.0), max: Vec3::ONE });
            let screen_up = cam.view().inverse().y_axis.truncate();
            assert!((screen_up - Vec3::NEG_Z).length() < 1e-2, "{angle}: screen up {screen_up}");
            assert!((cam.forward() - Vec3::NEG_Y).length() < 2e-3, "{angle}: {}", cam.forward()); // 1 mrad off the pole
        }
    }

    #[test]
    fn straight_up_keeps_the_viewpoints_up_too() {
        let vp = Viewpoint {
            position: Vec3::ZERO,
            orientation: glam::DQuat::from_axis_angle(glam::DVec3::X, std::f64::consts::FRAC_PI_2 + 3.67e-6).as_quat(),
            ..Default::default()
        };
        let cam = OrbitCamera::from_viewpoint(&vp, Aabb { min: Vec3::splat(-1.0), max: Vec3::ONE });
        let screen_up = cam.view().inverse().y_axis.truncate();
        assert!((screen_up - vp.up()).length() < 1e-2, "screen up {screen_up}, viewpoint up {}", vp.up());
    }

    #[test]
    fn a_rolled_viewpoint_shows_a_rolled_picture() {
        // On its side, upside down, and turned about a slanted axis: the picture's up is the Viewpoint's.
        for (axis, angle) in [
            (Vec3::Z, 1.2),
            (Vec3::Z, 3.1),
            (Vec3::new(0.6, 0.0, 0.8), 2.4),
            (Vec3::X, 2.9),
            (Vec3::new(0.6, 0.8, 0.0), -2.0),
        ] {
            let vp = Viewpoint {
                position: Vec3::new(1.0, 2.0, 3.0),
                orientation: glam::Quat::from_axis_angle(axis, angle),
                ..Default::default()
            };
            let cam = OrbitCamera::from_viewpoint(&vp, Aabb { min: Vec3::splat(-1.0), max: Vec3::ONE });
            let screen_up = cam.view().inverse().y_axis.truncate();
            assert!(
                (screen_up - vp.up()).length() < 1e-3,
                "{axis} {angle}: screen up {screen_up}, viewpoint up {}",
                vp.up()
            );
        }
    }

    #[test]
    fn an_ortho_viewpoint_sees_its_box_in_parallel() {
        let vp = Viewpoint { ortho: Some([-2.0, -1.0, 2.0, 1.0]), ..Default::default() };
        let cam = OrbitCamera::from_viewpoint(&vp, Aabb { min: Vec3::splat(-1.0), max: Vec3::ONE });
        let m = cam.projection(2.0) * cam.view();
        // The box's corner lands on the screen's, near or far: no perspective.
        for z in [0.0, -5.0] {
            let p = m.project_point3(Vec3::new(2.0, 1.0, z));
            assert!((p.x - 1.0).abs() < 1e-4 && (p.y - 1.0).abs() < 1e-4, "{p} at z {z}");
        }
        // A squarer screen widens the box upward instead of squashing it.
        let p = (cam.projection(1.0) * cam.view()).project_point3(Vec3::new(2.0, 2.0, 0.0));
        assert!((p.x - 1.0).abs() < 1e-4 && (p.y - 1.0).abs() < 1e-4, "{p}");
        // Rays are parallel, and start in front of everything.
        let (oa, da) = cam.pixel_ray(10.0, 10.0, 200.0, 100.0);
        let (ob, db) = cam.pixel_ray(190.0, 90.0, 200.0, 100.0);
        assert!(da.abs_diff_eq(db, 1e-5) && da.abs_diff_eq(Vec3::NEG_Z, 1e-5), "{da} {db}");
        assert!(oa.z > 1.0 && (oa.x - ob.x).abs() > 3.0, "{oa} {ob}");
        // Zooming out (backing off) grows the box.
        let mut far = cam;
        far.distance *= 2.0;
        let p = (far.projection(2.0) * far.view()).project_point3(Vec3::new(2.0, 1.0, 0.0));
        assert!((p.x - 0.5).abs() < 1e-4, "{p}");
    }

    #[test]
    fn tall_screens_widen_the_vertical_fov() {
        let cam = OrbitCamera::framing(Aabb::EMPTY);
        assert!(cam.fov_y(0.5) > cam.fov_y(2.0));
    }
}
