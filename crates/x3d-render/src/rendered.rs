//! RenderedTexture (X3D 4.1): the scene seen from a Viewpoint, drawn into a 2D texture that surfaces
//! show like an image.
//!
//! 🎨 **A camera inside the scene.** It is a GeneratedCubeMapTexture with one face: instead of six
//! 90° pictures from a shape's centre, one picture from the texture's `viewpoint`, with that
//! Viewpoint's field of view (or OrthoViewpoint box) over the texture's `dimensions`. The picture is
//! taken before the cubes and the frame, so both show this frame's. The draws that show the texture
//! are left out of it (a GPU cannot read a texture while drawing into it, and a picture cannot hold
//! itself), and so are the texture's `excludeNodes`.
//!
//! The Background goes in first, looked up along each texel's ray in the cube the Background
//! approximation already builds (the cube-face pass of `reflect.rs`, with the camera's inverse
//! projection). Layer 0 only, built-in shading, like the cubes; `update` works as theirs does.

use glam::camera::rh::proj::directx;
use glam::{Mat4, Vec3};
use x3d_scene::Viewpoint;

use crate::uniforms::FrameUniform;

/// The camera's view (world → camera) and projection over a `width`×`height` picture.
pub fn camera(vp: &Viewpoint, (width, height): (u32, u32), (near, far): (f32, f32)) -> (Mat4, Mat4) {
    let view = Mat4::from_rotation_translation(vp.orientation, vp.position).inverse();
    let aspect = width as f32 / height.max(1) as f32;
    let proj = match vp.ortho {
        Some(fov) => {
            let (lo, hi) = x3d_scene::layering::ortho_box(fov, aspect);
            directx::orthographic(lo.x, hi.x, lo.y, hi.y, near, far)
        }
        None => {
            // X3D's field of view spans the smaller side.
            let fov = vp.field_of_view.clamp(1e-3, 3.1);
            let fov_y = if aspect >= 1.0 { fov } else { 2.0 * ((fov * 0.5).tan() / aspect).atan() };
            directx::perspective(fov_y, aspect, near, far)
        }
    };
    (view, proj)
}

/// Near and far planes for a camera at `eye` in a scene with these bounds; an orthographic camera
/// also sees what is behind it, as far as in front (parallel depth is linear, so this costs little).
pub fn near_far(vp: &Viewpoint, bounds: &x3d_scene::Aabb) -> (f32, f32) {
    let (near, far) = crate::reflect::near_far(vp.position, bounds);
    if vp.ortho.is_some() { (-far, far) } else { (near, far) }
}

/// The frame uniform for drawing the picture, made from the main frame's (lights, shadows, fog and
/// clip planes stay; the camera, the target and the debug view go), and the inverse that turns its
/// clip space into view directions for the Background.
pub fn frame(main: &FrameUniform, vp: &Viewpoint, size: (u32, u32), range: (f32, f32)) -> (FrameUniform, Mat4) {
    let (view, proj) = camera(vp, size, range);
    let view_proj = proj * view;
    let mut f = *main;
    f.view_proj = view_proj.to_cols_array_2d();
    f.view = view.to_cols_array_2d();
    f.camera_pos = vp.position.extend(main.camera_pos[3]).to_array();
    // Lit, and encoded by the shader: the target is a plain (not sRGB) RGBA8 texture, as a cube's.
    f.params[1] = 0;
    f.params[3] &= !(1 | 4);
    f.near_far = [range.0, range.1, range.0, range.1];
    f.viewport = [size.0 as f32, size.1 as f32, main.viewport[2], 0.0];
    f.clusters[3] = 0;
    f.layers[0].view_proj = f.view_proj;
    f.layers[0].eye = vp.position.extend(0.0).to_array();
    f.layers[0].depth = [1.0, 0.0, 0.0, 0.0];
    f.layers[0].rect = [-1.0, -1.0, 1.0, 1.0];
    let turn = Mat4::from_quat(vp.orientation.inverse());
    (f, (proj * turn).inverse())
}

/// Where a world point lands in the picture, as texel coordinates from the top left (tests).
pub fn texel_of(vp: &Viewpoint, size: (u32, u32), range: (f32, f32), p: Vec3) -> Option<(f32, f32)> {
    let (view, proj) = camera(vp, size, range);
    let clip = proj * view * p.extend(1.0);
    (clip.w > 0.0).then(|| {
        let ndc = clip.truncate() / clip.w;
        ((ndc.x + 1.0) * 0.5 * size.0 as f32, (1.0 - ndc.y) * 0.5 * size.1 as f32)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_point_ahead_lands_in_the_middle_and_up_is_up() {
        let vp = Viewpoint { position: Vec3::new(0.0, 0.0, 5.0), ..Default::default() };
        let (x, y) = texel_of(&vp, (64, 32), (0.1, 100.0), Vec3::ZERO).unwrap();
        assert!((x - 32.0).abs() < 1e-3 && (y - 16.0).abs() < 1e-3);
        let (_, y_up) = texel_of(&vp, (64, 32), (0.1, 100.0), Vec3::Y).unwrap();
        assert!(y_up < 16.0, "+Y is toward the top row");
        let (x_right, _) = texel_of(&vp, (64, 32), (0.1, 100.0), Vec3::X).unwrap();
        assert!(x_right > 32.0);
    }

    #[test]
    fn the_field_of_view_spans_the_smaller_side() {
        let vp = Viewpoint {
            position: Vec3::new(0.0, 0.0, 1.0),
            field_of_view: std::f32::consts::FRAC_PI_2,
            ..Default::default()
        };
        // 90° at distance 1: ±1 reaches the edges of the smaller side.
        let (_, y) = texel_of(&vp, (64, 32), (0.1, 10.0), Vec3::new(0.0, 1.0, 0.0)).unwrap();
        assert!(y.abs() < 1e-3);
        let (x, _) = texel_of(&vp, (32, 64), (0.1, 10.0), Vec3::new(1.0, 0.0, 0.0)).unwrap();
        assert!((x - 32.0).abs() < 1e-3);
    }

    #[test]
    fn the_sky_inverse_points_down_the_view() {
        let vp = Viewpoint {
            position: Vec3::new(3.0, 1.0, 2.0),
            orientation: glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            ..Default::default()
        };
        let (_, inv) = frame(&bytemuck::Zeroable::zeroed(), &vp, (16, 16), (0.1, 50.0));
        let far = inv * glam::Vec4::new(0.0, 0.0, 1.0, 1.0);
        let near = inv * glam::Vec4::new(0.0, 0.0, 0.0, 1.0);
        let d = (far.truncate() / far.w - near.truncate() / near.w).normalize();
        assert!(d.distance(vp.forward()) < 1e-4, "{d} vs {}", vp.forward());
    }
}
