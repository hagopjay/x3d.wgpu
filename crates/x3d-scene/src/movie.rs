//! MovieTexture (19775-1 16.4.2): moving pictures from animated GIF and APNG files.
//!
//! 🎨 **One picture, many frames.** The frames are decoded at load with the same `image` crate as every other
//! texture and laid out in a grid on one picture (an atlas), which the renderer uploads like any ImageTexture.
//! Playing is then only a texture matrix: each frame scales the shape's texture coordinates into its own cell
//! of the grid ([`Movie::frame_matrix`]), on top of the Appearance's TextureTransform. So the renderer needs
//! nothing new, and a still (`render --time 2.5`) shows the frame of that moment.
//!
//! Time works as for a TimeSensor: `startTime`, `stopTime`, `loop`, `speed` (negative plays backwards), with
//! `isActive`, `elapsedTime` and `duration_changed` sent. Each frame shows for its own delay from the file.
//!
//! Approximations: video files (MPEG-1, MP4, WebM…) have no decoder here, so they are drawn untextured and
//! reported; texture coordinates outside 0–1 show the neighbouring frames rather than repeating one; frames
//! past the atlas' 8192-pixel limit are dropped evenly (reported); `pauseTime` / `resumeTime` are read but a
//! pause only holds the frame; the movie's sound is not played.

use glam::{Mat4, Vec3};

use crate::Scene;
use crate::runtime::Value;

/// The largest side of the atlas (wgpu's default `max_texture_dimension_2d`).
const MAX_SIDE: u32 = 8192;
/// At most this many decoded bytes (256 MiB) and frames are read from one file.
const MAX_DECODED: u64 = 256 << 20;
const MAX_FRAMES: usize = 4096;

/// Decoded frames, laid out on one picture.
#[derive(Debug)]
pub struct Atlas {
    pub image: image::RgbaImage,
    pub cols: u32,
    pub rows: u32,
    /// When each frame ends, in seconds from the start (one per frame, increasing).
    pub ends: Vec<f64>,
    /// Frames dropped to fit the atlas.
    pub dropped: usize,
}

/// Decode an animated GIF or (A)PNG. `None` when the bytes are neither (a video, say).
pub fn decode(bytes: &[u8]) -> Option<Atlas> {
    use image::AnimationDecoder;
    // Frames are read one at a time and reading stops at a memory budget, so a long or huge file cannot
    // decode without bound (the frames past it are dropped, as frames that do not fit the atlas are).
    let take = |frames: image::Frames<'_>| -> Option<Vec<image::Frame>> {
        let mut kept = Vec::new();
        let mut bytes = 0u64;
        for frame in frames {
            let frame = frame.ok()?;
            let (w, h) = frame.buffer().dimensions();
            bytes += u64::from(w) * u64::from(h) * 4;
            if bytes > MAX_DECODED || kept.len() >= MAX_FRAMES {
                break;
            }
            kept.push(frame);
        }
        Some(kept)
    };
    let frames: Vec<image::Frame> = match image::guess_format(bytes).ok()? {
        image::ImageFormat::Gif => {
            take(image::codecs::gif::GifDecoder::new(std::io::Cursor::new(bytes)).ok()?.into_frames())?
        }
        image::ImageFormat::Png => {
            let png = image::codecs::png::PngDecoder::new(std::io::Cursor::new(bytes)).ok()?;
            if png.is_apng().ok()? {
                take(png.apng().ok()?.into_frames())?
            } else {
                let still = image::load_from_memory(bytes).ok()?.to_rgba8();
                vec![image::Frame::new(still)]
            }
        }
        _ => return None,
    };
    if frames.is_empty() {
        return None;
    }
    let (w, h) = frames[0].buffer().dimensions();
    if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
        return None;
    }
    // How many frames fit: a near-square grid no wider or taller than MAX_SIDE.
    let fit = (MAX_SIDE / w).max(1) * (MAX_SIDE / h).max(1);
    let keep: Vec<usize> = if frames.len() as u32 <= fit {
        (0..frames.len()).collect()
    } else {
        (0..fit as usize).map(|k| k * frames.len() / fit as usize).collect()
    };
    let n = keep.len() as u32;
    let mut cols = (f64::from(n).sqrt().ceil() as u32).clamp(1, (MAX_SIDE / w).max(1));
    let rows = n.div_ceil(cols);
    if rows * h > MAX_SIDE {
        cols = n.div_ceil((MAX_SIDE / h).max(1));
    }
    let rows = n.div_ceil(cols);
    let mut image = image::RgbaImage::new(cols * w, rows * h);
    // Each frame's delay counts from the last kept frame on, so dropping frames keeps the length.
    let delay = |f: &image::Frame| {
        let (num, den) = f.delay().numer_denom_ms();
        let ms = f64::from(num) / f64::from(den.max(1));
        // Browsers play a 0 or 10 ms GIF delay as 100 ms.
        if ms <= 10.0 { 0.1 } else { ms / 1000.0 }
    };
    let mut ends = Vec::with_capacity(keep.len());
    let mut t = 0.0;
    for (slot, &k) in keep.iter().enumerate() {
        let next = keep.get(slot + 1).copied().unwrap_or(frames.len());
        t += frames[k..next].iter().map(delay).sum::<f64>();
        ends.push(t);
        let (c, r) = (slot as u32 % cols, slot as u32 / cols);
        let frame = image::imageops::resize(frames[k].buffer(), w, h, image::imageops::FilterType::Nearest);
        image::imageops::replace(&mut image, &frame, i64::from(c * w), i64::from(r * h));
    }
    Some(Atlas { image, cols, rows, ends, dropped: frames.len() - keep.len() })
}

/// One MovieTexture, playing.
#[derive(Debug, Clone, PartialEq)]
pub struct Movie {
    /// The materials it is the texture of, with each one's own texture matrix (its TextureTransform).
    pub materials: Vec<(u32, Mat4)>,
    pub cols: u32,
    pub rows: u32,
    pub ends: Vec<f64>,
    pub looping: bool,
    pub speed: f64,
    pub start: f64,
    pub stop: f64,
    pub pause: f64,
    pub resume: f64,
    pub active: bool,
    /// The frame shown now.
    pub shown: Option<u32>,
    /// `duration_changed` still to be sent (the first frame).
    pub announce: bool,
}

impl Movie {
    pub fn frames(&self) -> u32 {
        self.ends.len() as u32
    }

    /// Seconds for one play through, at speed 1.
    pub fn duration(&self) -> f64 {
        self.ends.last().copied().unwrap_or(0.0)
    }

    /// The texture matrix that shows frame `k` (in X3D texture space: t up, frame 0 in the top-left cell).
    pub fn frame_matrix(&self, k: u32) -> Mat4 {
        let (c, r) = (k % self.cols, k / self.cols);
        let (cols, rows) = (self.cols as f32, self.rows as f32);
        Mat4::from_translation(Vec3::new(c as f32 / cols, (rows - 1.0 - r as f32) / rows, 0.0))
            * Mat4::from_scale(Vec3::new(1.0 / cols, 1.0 / rows, 1.0))
    }

    /// The frame at media time `t` seconds into the movie.
    fn frame_at(&self, t: f64) -> u32 {
        let d = self.duration();
        let t = if self.looping && d > 0.0 { t.rem_euclid(d) } else { t.clamp(0.0, d) };
        (self.ends.partition_point(|&e| e <= t) as u32).min(self.frames().saturating_sub(1))
    }

    /// Events into it.
    pub fn receive(&mut self, field: &str, v: Value) {
        let Some(x) = v.time() else {
            if let ("loop", Some(b)) = (field, v.boolean()) {
                self.looping = b;
            }
            return;
        };
        match field {
            "startTime" if !self.active => self.start = x,
            "stopTime" => self.stop = x,
            "pauseTime" => self.pause = x,
            "resumeTime" => self.resume = x,
            "speed" => self.speed = x,
            _ => {}
        }
    }

    /// The frame for `now`, and the events it sends.
    fn step(&mut self, now: f64) -> (u32, Vec<(&'static str, Value)>) {
        let mut out = Vec::new();
        if std::mem::take(&mut self.announce) {
            out.push(("duration", Value::Time(self.duration())));
        }
        let d = self.duration() / self.speed.abs().max(1e-9);
        let started = now >= self.start;
        let stopped = self.stop > self.start && now >= self.stop;
        let ended = !self.looping && now >= self.start + d;
        let active = started && !stopped && !ended;
        if active != self.active {
            self.active = active;
            out.push(("isActive", Value::Bool(active)));
        }
        let paused = self.pause > self.resume && self.pause > self.start && now >= self.pause;
        // While paused the frame of the pause holds; after stopping, the frame it stopped on.
        let until = if paused {
            self.pause
        } else if stopped {
            self.stop
        } else {
            now
        };
        let elapsed = (until - self.start).max(0.0) * self.speed.abs();
        let t = if self.speed < 0.0 { self.duration() - elapsed } else { elapsed };
        if active {
            out.push(("elapsedTime", Value::Time(now - self.start)));
        }
        let frame = if started { self.frame_at(t) } else { 0 };
        (frame, out)
    }
}

/// A TextureTransform can move [0,1]² by whole texture widths (with a centre, `scale -1` maps u to −u−1), which is
/// invisible on a repeating texture but would leave the movie's atlas cell. Shift it back by whole units so the
/// unit square lands on [0,1]² again.
fn into_unit_square(base: Mat4) -> Mat4 {
    let corners = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::new(1.0, 1.0, 0.0)].map(|c| base.transform_point3(c));
    let lo = corners.iter().fold(Vec3::splat(f32::INFINITY), |a, c| a.min(*c));
    let shift = -(lo + Vec3::splat(1e-4)).floor();
    Mat4::from_translation(Vec3::new(shift.x, shift.y, 0.0)) * base
}

impl Scene {
    /// Show each MovieTexture's frame for `now`. True when a texture matrix changed (the materials and their draws
    /// are updated); the events to send come back for the cascade: (event-graph node, field, value).
    pub(crate) fn step_movies(&mut self, now: f64) -> (bool, Vec<(u32, &'static str, Value)>) {
        let mut changed = Vec::new();
        let mut events = Vec::new();
        for (i, movie) in self.movies.iter_mut().enumerate() {
            let (frame, out) = movie.step(now);
            if !out.is_empty() {
                let source = self.animation.nodes.iter().position(|n| {
                    matches!(n, crate::runtime::AnimNode::Target(crate::runtime::Target::Movie(m)) if *m as usize == i)
                });
                if let Some(s) = source {
                    events.extend(out.into_iter().map(|(f, v)| (s as u32, f, v)));
                }
            }
            if movie.shown != Some(frame) {
                movie.shown = Some(frame);
                let m = movie.frame_matrix(frame);
                for &(id, base) in &movie.materials {
                    self.materials[id as usize].texture_matrix = m * into_unit_square(base);
                    changed.push(id);
                }
            }
        }
        if !changed.is_empty() {
            for d in &mut self.draws {
                if changed.contains(&d.material_id) {
                    d.material = self.materials[d.material_id as usize].clone();
                }
            }
        }
        (!changed.is_empty(), events)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn mirror_stays_in_cell() {
        use glam::{Mat4, Vec3};
        let c = Vec3::new(0.5, 0.5, 0.0);
        let mirror =
            Mat4::from_translation(-c) * Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)) * Mat4::from_translation(c);
        let m = super::into_unit_square(mirror);
        assert!((m.transform_point3(Vec3::ZERO) - Vec3::X).length() < 1e-5);
        assert!((m.transform_point3(Vec3::X)).length() < 1e-5);
    }

    use super::*;

    /// An animated GIF of `n` 4×2 frames, frame k all grey level 40·k, 50 ms each.
    pub(crate) fn gif(n: u8) -> Vec<u8> {
        let mut bytes = Vec::new();
        {
            let mut enc = image::codecs::gif::GifEncoder::new(&mut bytes);
            enc.set_repeat(image::codecs::gif::Repeat::Infinite).unwrap();
            for k in 0..n {
                let img = image::RgbaImage::from_pixel(4, 2, image::Rgba([40 * k, 40 * k, 40 * k, 255]));
                let delay = image::Delay::from_numer_denom_ms(50, 1);
                enc.encode_frame(image::Frame::from_parts(img, 0, 0, delay)).unwrap();
            }
        }
        bytes
    }

    #[test]
    fn frames_go_into_a_grid_with_their_delays() {
        let a = decode(&gif(5)).unwrap();
        assert_eq!((a.cols, a.rows), (3, 2));
        assert_eq!(a.image.dimensions(), (12, 4));
        assert_eq!(a.ends.len(), 5);
        assert!((a.ends[4] - 0.25).abs() < 1e-9);
        // Frame 4 sits in column 1 of row 1.
        assert_eq!(a.image.get_pixel(4, 2).0, [160, 160, 160, 255]);
        assert!(decode(b"not a movie").is_none());
    }

    #[test]
    fn the_frame_matrix_picks_its_cell_with_t_up() {
        let m = Movie {
            materials: Vec::new(),
            cols: 3,
            rows: 2,
            ends: vec![0.05, 0.1, 0.15, 0.2, 0.25],
            looping: true,
            speed: 1.0,
            start: 0.0,
            stop: 0.0,
            pause: 0.0,
            resume: 0.0,
            active: false,
            shown: None,
            announce: false,
        };
        // Frame 0: top-left cell, s in [0, 1/3], t in [1/2, 1].
        let p = m.frame_matrix(0).transform_point3(Vec3::new(1.0, 0.0, 0.0));
        assert!((p - Vec3::new(1.0 / 3.0, 0.5, 0.0)).length() < 1e-6, "{p}");
        // Frame 4: bottom row, middle column.
        let p = m.frame_matrix(4).transform_point3(Vec3::ZERO);
        assert!((p - Vec3::new(1.0 / 3.0, 0.0, 0.0)).length() < 1e-6, "{p}");
        assert_eq!(m.frame_at(0.12), 2);
        assert_eq!(m.frame_at(0.27), 0, "looping");
    }
}
