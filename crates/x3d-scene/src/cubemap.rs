//! `ImageCubeMapTexture`: one picture holding all six faces of a cube, cut apart at load.
//!
//! 🎨 Four layouts are recognised by the picture's shape:
//! - **horizontal cross** (4 : 3): top above the second column; left, front, right, back across the
//!   middle row; bottom below;
//! - **vertical cross** (3 : 4): the same middle three, top and bottom, and back upside down at the foot;
//! - **strip** (6 : 1 or 1 : 6): right, left, top, bottom, back, front (the GPU's +X −X +Y −Y +Z −Z);
//! - **equirectangular panorama** (2 : 1): longitude across, latitude up; the middle of the picture
//!   is the front (−Z).
//!
//! X3D names the faces from a viewer looking down −Z: front −Z, back +Z, left −X, right +X, top +Y,
//! bottom −Y. Faces come out in the GPU's order, as [`crate::CubeMap`] keeps them. DDS and KTX files are
//! not read.

use glam::Vec3;
use image::RgbaImage;

/// The layouts [`split`] knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    HorizontalCross,
    VerticalCross,
    Strip,
    VerticalStrip,
    Equirectangular,
}

/// Which layout a `w` × `h` picture is in.
pub fn layout_of(w: u32, h: u32) -> Option<Layout> {
    let (w, h) = (u64::from(w), u64::from(h));
    Some(match () {
        _ if w * 3 == h * 4 => Layout::HorizontalCross,
        _ if w * 4 == h * 3 => Layout::VerticalCross,
        _ if w == h * 6 => Layout::Strip,
        _ if h == w * 6 => Layout::VerticalStrip,
        _ if w == h * 2 => Layout::Equirectangular,
        _ => return None,
    })
}

/// The direction through texel (x, y) of GPU cube face `face` (the wgpu / Vulkan convention).
pub fn texel_dir(face: usize, x: u32, y: u32, size: u32) -> Vec3 {
    let u = 2.0 * (x as f32 + 0.5) / size as f32 - 1.0;
    let v = 2.0 * (y as f32 + 0.5) / size as f32 - 1.0;
    match face {
        0 => Vec3::new(1.0, -v, -u),
        1 => Vec3::new(-1.0, -v, u),
        2 => Vec3::new(u, 1.0, v),
        3 => Vec3::new(u, -1.0, -v),
        4 => Vec3::new(u, -v, 1.0),
        _ => Vec3::new(-u, -v, -1.0),
    }
    .normalize()
}

/// Cut `img` into six faces (GPU order). `None` if its shape is not one of the layouts.
pub fn split(img: &RgbaImage) -> Option<[RgbaImage; 6]> {
    let (w, h) = img.dimensions();
    let cut = |col: u32, row: u32, s: u32| image::imageops::crop_imm(img, col * s, row * s, s, s).to_image();
    Some(match layout_of(w, h)? {
        Layout::HorizontalCross => {
            let s = w / 4;
            [cut(2, 1, s), cut(0, 1, s), cut(1, 0, s), cut(1, 2, s), cut(3, 1, s), cut(1, 1, s)]
        }
        Layout::VerticalCross => {
            let s = w / 3;
            let back = image::imageops::rotate180(&cut(1, 3, s));
            [cut(2, 1, s), cut(0, 1, s), cut(1, 0, s), cut(1, 2, s), back, cut(1, 1, s)]
        }
        Layout::Strip => {
            let s = h;
            std::array::from_fn(|i| cut(i as u32, 0, s))
        }
        Layout::VerticalStrip => {
            let s = w;
            std::array::from_fn(|i| cut(0, i as u32, s))
        }
        Layout::Equirectangular => {
            let s = (h / 2).clamp(1, 1024);
            std::array::from_fn(|face| {
                RgbaImage::from_fn(s, s, |x, y| {
                    let d = texel_dir(face, x, y, s);
                    // Longitude 0 at −Z (the picture's middle), growing toward +X; latitude up.
                    let lon = d.x.atan2(-d.z);
                    let lat = d.y.clamp(-1.0, 1.0).asin();
                    let u = 0.5 + lon / std::f32::consts::TAU;
                    let v = 0.5 - lat / std::f32::consts::PI;
                    let px = ((u * w as f32) as u32).min(w - 1);
                    let py = ((v * h as f32) as u32).min(h - 1);
                    *img.get_pixel(px, py)
                })
            })
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cross whose six squares are six colours.
    fn cross() -> RgbaImage {
        let mut img = RgbaImage::new(8, 6);
        let mut paint = |col: u32, row: u32, c: [u8; 4]| {
            for y in 0..2 {
                for x in 0..2 {
                    img.put_pixel(col * 2 + x, row * 2 + y, image::Rgba(c));
                }
            }
        };
        paint(1, 0, [0, 255, 0, 255]); // top
        paint(0, 1, [255, 0, 0, 255]); // left
        paint(1, 1, [0, 0, 255, 255]); // front
        paint(2, 1, [255, 255, 0, 255]); // right
        paint(3, 1, [0, 255, 255, 255]); // back
        paint(1, 2, [255, 0, 255, 255]); // bottom
        img
    }

    #[test]
    fn a_horizontal_cross_comes_apart_in_gpu_order() {
        let faces = split(&cross()).unwrap();
        let colours: Vec<[u8; 4]> = faces.iter().map(|f| f.get_pixel(0, 0).0).collect();
        // right, left, top, bottom, back (+Z), front (−Z)
        assert_eq!(
            colours,
            [
                [255, 255, 0, 255],
                [255, 0, 0, 255],
                [0, 255, 0, 255],
                [255, 0, 255, 255],
                [0, 255, 255, 255],
                [0, 0, 255, 255]
            ]
        );
        assert!(faces.iter().all(|f| f.dimensions() == (2, 2)));
    }

    #[test]
    fn layouts_by_shape() {
        assert_eq!(layout_of(1024, 768), Some(Layout::HorizontalCross));
        assert_eq!(layout_of(768, 1024), Some(Layout::VerticalCross));
        assert_eq!(layout_of(600, 100), Some(Layout::Strip));
        assert_eq!(layout_of(2048, 1024), Some(Layout::Equirectangular));
        assert_eq!(layout_of(500, 400), None);
    }

    #[test]
    fn an_equirectangular_picture_puts_its_middle_in_front() {
        // Left half red, right half blue: the middle column (front, −Z) sits on the seam;
        // +X (right) is a quarter turn right of the middle, in the blue half.
        let img =
            RgbaImage::from_fn(64, 32, |x, _| image::Rgba(if x < 32 { [255, 0, 0, 255] } else { [0, 0, 255, 255] }));
        let faces = split(&img).unwrap();
        assert_eq!(faces[0].get_pixel(8, 8).0, [0, 0, 255, 255], "+X is blue");
        assert_eq!(faces[1].get_pixel(8, 8).0, [255, 0, 0, 255], "−X is red");
    }
}
