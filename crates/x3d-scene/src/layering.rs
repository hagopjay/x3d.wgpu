//! X3D Layering and Layout (19775-1 clauses 35 and 36).
//!
//! - A `LayerSet` lists `Layer`s and `LayoutLayer`s; its `order` says which are drawn, back to front.
//!   Layer 0 is everything outside the LayerSet. Each layer has its own camera (its first Viewpoint
//!   or OrthoViewpoint; a LayoutLayer's is an OrthoViewpoint with the default field of view), its own
//!   lights, and a `Viewport` rectangle of the window it is drawn in. The renderer draws each layer
//!   in front of the ones before it ([`Scene::layer_order`]).
//! - A `Layout` (in a `LayoutLayer` or a `LayoutGroup`) places its children in a rectangle of its
//!   parent's: aligned, offset and sized in world units, fractions of the parent or pixels, and
//!   scaled to that rectangle, to pixels or not at all. That depends on the window's size, so the
//!   loader leaves a [`Local::Layout`] node in the transform tree and [`Scene::set_viewport`] fills it in.
//! - Text with a `ScreenFontStyle` is `pointSize` points tall on the screen (at 96 pixels per inch)
//!   and faces it: a [`Local::Screen`] node, kept up to date by [`Scene::set_viewport`] and
//!   [`Scene::set_viewer`].

use glam::camera::rh::proj::directx;
use glam::{Mat4, Quat, Vec2, Vec3};

use crate::Scene;
use crate::runtime::Local;

/// Pixels per point: CSS's 96 pixels per inch over 72 points per inch, as browsers measure.
pub const PIXELS_PER_POINT: f32 = 96.0 / 72.0;

/// One layer of a LayerSet (or layer 0, the scene outside one).
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    /// Its DEF ("" for layer 0 or none).
    pub def: String,
    pub camera: LayerCamera,
    /// The `Viewport` it is drawn in: left, right, bottom, top, as fractions of the window.
    pub clip: [f32; 4],
    /// X3D `pickable` (pointing-device sensors in layers other than 0 are not run yet).
    pub pickable: bool,
    /// Its own Background: the first sky colour and 1 − transparency (drawn flat behind it).
    pub background: Option<glam::Vec4>,
    /// Its own Fog.
    pub fog: Option<crate::scene::Fog>,
}

impl Default for Layer {
    fn default() -> Self {
        Self {
            def: String::new(),
            camera: LayerCamera::Main,
            clip: [0.0, 1.0, 0.0, 1.0],
            pickable: true,
            background: None,
            fog: None,
        }
    }
}

/// Where a layer is seen from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LayerCamera {
    /// The viewer's own camera (layer 0, and a Layer without a Viewpoint of its own).
    Main,
    /// A Viewpoint in the layer: `field_of_view` radians across the smaller side.
    Perspective { position: Vec3, orientation: Quat, field_of_view: f32 },
    /// An OrthoViewpoint (and a LayoutLayer's default one): `field_of_view` is min x, min y, max x,
    /// max y in its own space, widened to the viewport's shape.
    Ortho { position: Vec3, orientation: Quat, field_of_view: [f32; 4] },
}

impl LayerCamera {
    /// The default camera of a LayoutLayer: an OrthoViewpoint at (0, 0, 10) seeing −1…1.
    pub const LAYOUT: Self = Self::Ortho {
        position: Vec3::new(0.0, 0.0, 10.0),
        orientation: Quat::IDENTITY,
        field_of_view: [-1.0, -1.0, 1.0, 1.0],
    };
}

/// Near and far planes of a layer's own camera.
const NEAR: f32 = 0.01;
const FAR: f32 = 1000.0;

impl Layer {
    /// The window fraction it covers (width, height).
    pub fn clip_size(&self) -> Vec2 {
        let [l, r, b, t] = self.clip;
        Vec2::new((r - l).clamp(0.0, 1.0), (t - b).clamp(0.0, 1.0))
    }

    /// Its viewport's width / height in a window of `window_aspect`.
    pub fn aspect(&self, window_aspect: f32) -> f32 {
        let s = self.clip_size();
        window_aspect * s.x / s.y.max(1e-6)
    }

    /// Its camera's view and projection (wgpu depth 0..1) for its viewport, before the viewport is
    /// placed in the window ([`Layer::to_window`]). `None` for [`LayerCamera::Main`].
    pub fn view_projection(&self, window_aspect: f32) -> Option<(Mat4, Mat4)> {
        let aspect = self.aspect(window_aspect);
        match self.camera {
            LayerCamera::Main => None,
            LayerCamera::Perspective { position, orientation, field_of_view } => {
                let view = Mat4::from_rotation_translation(orientation, position).inverse();
                Some((view, directx::perspective(fov_y(field_of_view, aspect), aspect, NEAR, FAR)))
            }
            LayerCamera::Ortho { position, orientation, field_of_view } => {
                let view = Mat4::from_rotation_translation(orientation, position).inverse();
                let (lo, hi) = ortho_box(field_of_view, aspect);
                Some((view, directx::orthographic(lo.x, hi.x, lo.y, hi.y, NEAR, FAR)))
            }
        }
    }

    /// Where its camera is, in its world.
    pub fn eye(&self) -> Option<Vec3> {
        match self.camera {
            LayerCamera::Main => None,
            LayerCamera::Perspective { position, .. } | LayerCamera::Ortho { position, .. } => Some(position),
        }
    }

    /// Where a flat backdrop for its Background goes: (its world matrix, its side), far down the
    /// camera's view and wide enough to fill any viewport shape. `None` for the viewer's camera.
    pub fn backdrop(&self) -> Option<(Mat4, f32)> {
        const AT: f32 = FAR * 0.5;
        let (position, orientation, side) = match self.camera {
            LayerCamera::Main => return None,
            LayerCamera::Perspective { position, orientation, field_of_view } => {
                (position, orientation, 2.0 * AT * (field_of_view * 0.5).tan() * 20.0)
            }
            LayerCamera::Ortho { position, orientation, field_of_view: f } => {
                (position, orientation, (f[2] - f[0]).abs().max((f[3] - f[1]).abs()) * 50.0)
            }
        };
        Some((
            Mat4::from_rotation_translation(orientation, position) * Mat4::from_translation(Vec3::new(0.0, 0.0, -AT)),
            side,
        ))
    }

    /// Clip space of its viewport → clip space of the window (x and y squeezed into the rectangle).
    pub fn to_window(&self) -> Mat4 {
        let [l, r, b, t] = self.clip;
        let (sx, sy) = (r - l, t - b);
        let (ox, oy) = (l + r - 1.0, b + t - 1.0);
        Mat4::from_cols(
            glam::Vec4::new(sx, 0.0, 0.0, 0.0),
            glam::Vec4::new(0.0, sy, 0.0, 0.0),
            glam::Vec4::new(0.0, 0.0, 1.0, 0.0),
            glam::Vec4::new(ox, oy, 0.0, 1.0),
        )
    }

    /// Its viewport in window NDC: min x, min y, max x, max y.
    pub fn ndc_rect(&self) -> [f32; 4] {
        let [l, r, b, t] = self.clip;
        [l * 2.0 - 1.0, b * 2.0 - 1.0, r * 2.0 - 1.0, t * 2.0 - 1.0]
    }

    /// Width and height of its viewport in its own world units at the layout plane, for Layout's
    /// root rectangle: the OrthoViewpoint's box, or (a perspective camera's) the default ortho box.
    fn layout_size(&self, aspect: f32) -> Vec2 {
        let fov = match self.camera {
            LayerCamera::Ortho { field_of_view, .. } => field_of_view,
            _ => [-1.0, -1.0, 1.0, 1.0],
        };
        let (lo, hi) = ortho_box(fov, aspect);
        hi - lo
    }
}

/// X3D gives the field of view of the *smaller* side.
pub fn fov_y(fov: f32, aspect: f32) -> f32 {
    if aspect >= 1.0 { fov } else { 2.0 * ((fov * 0.5).tan() / aspect).atan() }
}

/// An OrthoViewpoint's `fieldOfView` box widened (never cut) to `aspect`.
pub fn ortho_box(fov: [f32; 4], aspect: f32) -> (Vec2, Vec2) {
    let lo = Vec2::new(fov[0], fov[1]);
    let hi = Vec2::new(fov[2], fov[3]);
    let (c, mut s) = ((lo + hi) * 0.5, (hi - lo).abs().max(Vec2::splat(1e-6)));
    if s.x / s.y < aspect {
        s.x = s.y * aspect;
    } else {
        s.y = s.x / aspect;
    }
    (c - s * 0.5, c + s * 0.5)
}

/// X3D Layout units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Unit {
    /// The parent's unit (at the top: FRACTION).
    #[default]
    World,
    Fraction,
    Pixel,
}

/// X3D Layout `scaleMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScaleMode {
    /// Keep the parent's scale (at the top: FRACTION).
    #[default]
    None,
    /// One unit is the rectangle.
    Fraction,
    /// The other direction's scale (both STRETCH: the larger side's).
    Stretch,
    /// One unit is one pixel.
    Pixel,
}

/// Where along a side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Align {
    /// LEFT or BOTTOM.
    Start,
    #[default]
    Center,
    /// RIGHT or TOP.
    End,
}

/// The fields of an X3D `Layout` node, each for x and y (a single value applies to both).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Layout {
    pub align: [Align; 2],
    pub offset: Vec2,
    pub offset_units: [Unit; 2],
    pub size: Vec2,
    pub size_units: [Unit; 2],
    pub scale_mode: [ScaleMode; 2],
}

impl Layout {
    /// From the strings and numbers of the node (missing fields at their defaults).
    pub fn from_fields(
        align: &[String],
        offset: &[f32],
        offset_units: &[String],
        size: &[f32],
        size_units: &[String],
        scale_mode: &[String],
    ) -> Self {
        fn pair<T: Copy>(v: &[String], default: T, f: impl Fn(&str) -> T) -> [T; 2] {
            let x = v.first().map_or(default, |s| f(s));
            [x, v.get(1).map_or(x, |s| f(s))]
        }
        let unit = |s: &str| match s {
            "FRACTION" => Unit::Fraction,
            "PIXEL" => Unit::Pixel,
            _ => Unit::World,
        };
        let num = |v: &[f32], d: f32| {
            let x = v.first().copied().unwrap_or(d);
            Vec2::new(x, v.get(1).copied().unwrap_or(x))
        };
        let align_x = align.first().map_or(Align::Center, |s| match s.as_str() {
            "LEFT" => Align::Start,
            "RIGHT" => Align::End,
            _ => Align::Center,
        });
        let align_y = align.get(1).map_or(Align::Center, |s| match s.as_str() {
            "BOTTOM" => Align::Start,
            "TOP" => Align::End,
            _ => Align::Center,
        });
        Self {
            align: [align_x, align_y],
            offset: num(offset, 0.0),
            offset_units: pair(offset_units, Unit::World, unit),
            size: num(size, 1.0),
            size_units: pair(size_units, Unit::World, unit),
            scale_mode: pair(scale_mode, ScaleMode::None, |s| match s {
                "FRACTION" => ScaleMode::Fraction,
                "STRETCH" => ScaleMode::Stretch,
                "PIXEL" => ScaleMode::Pixel,
                _ => ScaleMode::None,
            }),
        }
    }
}

/// A LayoutLayer's or LayoutGroup's Layout, placed in the transform tree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayoutBox {
    pub layout: Layout,
    /// Its node ([`Scene::nodes`], a [`Local::Layout`]).
    pub node: u32,
    /// The enclosing LayoutBox (index into [`Scene::layouts`]); its rectangle is this one's parent.
    pub parent: Option<u32>,
    pub layer: u32,
}

/// What one Layout decided: its rectangle's size in its layer's world units, and its units.
#[derive(Debug, Clone, Copy)]
struct Placed {
    size: Vec2,
    offset_units: [Unit; 2],
    size_units: [Unit; 2],
}

impl Scene {
    /// The layer `i` (layer 0 when the scene has no LayerSet).
    pub fn layer(&self, i: u32) -> Layer {
        self.layers.get(i as usize).cloned().unwrap_or_default()
    }

    /// The layers drawn, back to front (just layer 0 without a LayerSet).
    pub fn drawn_layers(&self) -> Vec<u32> {
        if self.layers.is_empty() { vec![0] } else { self.layer_order.clone() }
    }

    /// Whether layer `i` is drawn at all.
    pub fn layer_drawn(&self, i: u32) -> bool {
        if self.layers.is_empty() { i == 0 } else { self.layer_order.contains(&i) }
    }

    /// Whether anything depends on the window's size or the viewer's pose (Layouts, screen text).
    pub fn has_layouts(&self) -> bool {
        !self.layouts.is_empty() || self.nodes.iter().any(|n| matches!(n.local, Local::Screen { .. }))
    }

    /// The window is `width` × `height` pixels: lay out every Layout and size the screen text of
    /// layers with their own camera (layer 0's follows [`Scene::set_viewer`]). True if anything moved.
    pub fn set_viewport(&mut self, width: u32, height: u32) -> bool {
        self.viewport_px = Vec2::new(width.max(1) as f32, height.max(1) as f32);
        if !self.has_layouts() {
            return false;
        }
        let window_aspect = self.viewport_px.x / self.viewport_px.y;
        let mut moved = false;
        let mut placed: Vec<Placed> = Vec::with_capacity(self.layouts.len());
        for i in 0..self.layouts.len() {
            let b = self.layouts[i];
            let layer = self.layer(b.layer);
            let aspect = layer.aspect(window_aspect);
            let root = layer.layout_size(aspect);
            let pixels = self.viewport_px * layer.clip_size();
            let pixel = root / pixels.max(Vec2::ONE);
            let parent = b.parent.map(|p| placed[p as usize]);
            let parent_size = parent.map_or(root, |p| p.size);
            let l = b.layout;
            // A WORLD unit is the parent's; at the top, FRACTION.
            let resolve = |own: Unit, inherited: Option<Unit>| match own {
                Unit::World => inherited.unwrap_or(Unit::Fraction),
                u => u,
            };
            let size_units = [0, 1].map(|k| resolve(l.size_units[k], parent.map(|p| p.size_units[k])));
            let offset_units = [0, 1].map(|k| resolve(l.offset_units[k], parent.map(|p| p.offset_units[k])));
            let size = Vec2::from_array([0, 1].map(|k| match size_units[k] {
                Unit::Pixel => l.size[k] * pixel[k],
                _ => l.size[k] * parent_size[k],
            }));
            let mut t = Vec2::from_array([0, 1].map(|k| match l.align[k] {
                Align::Start => -(parent_size[k] - size[k]) * 0.5,
                Align::Center => 0.0,
                Align::End => (parent_size[k] - size[k]) * 0.5,
            }));
            t += Vec2::from_array([0, 1].map(|k| match offset_units[k] {
                Unit::Pixel => l.offset[k] * pixel[k],
                _ => l.offset[k] * parent_size[k],
            }));
            // The parent's world: keep its place and turn, set the scale here.
            let pn = self.nodes[b.node as usize].parent.unwrap_or(0) as usize;
            let pw = self.nodes[pn].world;
            let (pscale, prot, ptrans) = pw.to_scale_rotation_translation();
            let mode = |k: usize| match (l.scale_mode[k], parent.is_some()) {
                (ScaleMode::None, false) => ScaleMode::Fraction,
                (m, _) => m,
            };
            let mut scale = Vec2::from_array([0, 1].map(|k| match mode(k) {
                ScaleMode::None => [pscale.x, pscale.y][k],
                ScaleMode::Fraction => size[k],
                ScaleMode::Pixel => pixel[k],
                ScaleMode::Stretch => 1.0,
            }));
            match (mode(0), mode(1)) {
                (ScaleMode::Stretch, ScaleMode::Stretch) => scale = Vec2::splat(size.x.max(size.y)),
                (ScaleMode::Stretch, _) => scale.x = scale.y,
                (_, ScaleMode::Stretch) => scale.y = scale.x,
                _ => {}
            }
            let depth = (scale.x + scale.y) * 0.5;
            let world = Mat4::from_rotation_translation(prot, ptrans)
                * Mat4::from_translation(t.extend(0.0))
                * Mat4::from_scale(scale.extend(depth));
            let local = pw.inverse() * world;
            moved |= self.relocate(b.node as usize, local);
            // Later boxes need this world now.
            self.nodes[b.node as usize].world = pw * local;
            placed.push(Placed { size, offset_units, size_units });
        }
        for i in 0..self.nodes.len() {
            if let Local::Screen { layer, .. } = self.nodes[i].local
                && layer != 0
            {
                let l = self.layer(layer);
                if let Some((view, proj)) = l.view_projection(window_aspect) {
                    let pixels = self.viewport_px * l.clip_size();
                    let (_, orientation, _) = view.inverse().to_scale_rotation_translation();
                    moved |= self.size_screen_node(i, proj * view, pixels, orientation);
                }
            }
        }
        if moved {
            self.update_worlds();
            self.update_light_worlds();
        }
        moved
    }

    /// Size and turn layer 0's screen text for a viewer (`view_proj`, `orientation`). True if any moved.
    pub(crate) fn face_screen_text(&mut self, view_proj: Mat4, orientation: Quat) -> bool {
        let pixels = self.viewport_px;
        if pixels == Vec2::ZERO {
            return false;
        }
        let mut moved = false;
        for i in 0..self.nodes.len() {
            if matches!(self.nodes[i].local, Local::Screen { layer: 0, .. }) {
                moved |= self.size_screen_node(i, view_proj, pixels, orientation);
            }
        }
        moved
    }

    /// One screen-text node: `points` tall in pixels where it stands, facing the camera.
    fn size_screen_node(&mut self, i: usize, view_proj: Mat4, pixels: Vec2, orientation: Quat) -> bool {
        let Local::Screen { points, .. } = self.nodes[i].local else { return false };
        let pn = self.nodes[i].parent.unwrap_or(0) as usize;
        let pw = self.nodes[pn].world;
        let at = pw.transform_point3(Vec3::ZERO);
        // One world unit up the screen, in pixels, where the text stands.
        let up = orientation * Vec3::Y;
        let a = view_proj.project_point3(at);
        let b = view_proj.project_point3(at + up);
        let per_unit = ((b - a).truncate() * pixels * 0.5).length();
        if !per_unit.is_finite() || per_unit < 1e-9 {
            return false;
        }
        let s = points * PIXELS_PER_POINT / per_unit;
        let world = Mat4::from_scale_rotation_translation(Vec3::splat(s), orientation, at);
        self.relocate(i, pw.inverse() * world)
    }

    /// Set a Layout or Screen node's matrix; true if it changed.
    fn relocate(&mut self, i: usize, m: Mat4) -> bool {
        match &mut self.nodes[i].local {
            Local::Layout(old) | Local::Screen { matrix: old, .. } => {
                if old.abs_diff_eq(m, 1e-6) {
                    return false;
                }
                *old = m;
                true
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ortho_box_widens_to_the_window() {
        let (lo, hi) = ortho_box([-1.0, -1.0, 1.0, 1.0], 2.0);
        assert_eq!((lo, hi), (Vec2::new(-2.0, -1.0), Vec2::new(2.0, 1.0)));
        let (lo, hi) = ortho_box([-1.0, -1.0, 1.0, 1.0], 0.5);
        assert_eq!((lo, hi), (Vec2::new(-1.0, -2.0), Vec2::new(1.0, 2.0)));
    }

    #[test]
    fn a_viewport_lands_in_its_corner() {
        let l = Layer { clip: [0.5, 1.0, 0.0, 0.5], ..Layer::default() };
        let m = l.to_window();
        assert!(m.transform_point3(Vec3::new(-1.0, -1.0, 0.3)).abs_diff_eq(Vec3::new(0.0, -1.0, 0.3), 1e-6));
        assert!(m.transform_point3(Vec3::new(1.0, 1.0, 0.0)).abs_diff_eq(Vec3::new(1.0, 0.0, 0.0), 1e-6));
        assert_eq!(l.ndc_rect(), [0.0, -1.0, 1.0, 0.0]);
    }

    #[test]
    fn layout_fields_fill_both_directions() {
        let s = |v: &[&str]| v.iter().map(ToString::to_string).collect::<Vec<_>>();
        let l = Layout::from_fields(&s(&["LEFT", "TOP"]), &[4.0], &s(&["PIXEL"]), &[], &s(&[]), &s(&["PIXEL"]));
        assert_eq!(l.align, [Align::Start, Align::End]);
        assert_eq!(l.offset, Vec2::splat(4.0));
        assert_eq!(l.offset_units, [Unit::Pixel; 2]);
        assert_eq!(l.size, Vec2::ONE);
        assert_eq!(l.scale_mode, [ScaleMode::Pixel; 2]);
    }
}
