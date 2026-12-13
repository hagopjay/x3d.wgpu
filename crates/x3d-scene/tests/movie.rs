//! MovieTexture: animated GIF frames played through the texture matrix.

use glam::Vec3;

/// A data: url of an animated GIF with `n` 2×2 frames of 100 ms.
fn gif_url(n: u8) -> String {
    let mut bytes = Vec::new();
    {
        let mut enc = image::codecs::gif::GifEncoder::new(&mut bytes);
        for k in 0..n {
            let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([30 * k, 0, 0, 255]));
            enc.encode_frame(image::Frame::from_parts(img, 0, 0, image::Delay::from_numer_denom_ms(100, 1))).unwrap();
        }
    }
    format!("data:image/gif;base64,{}", base64(&bytes))
}

fn base64(b: &[u8]) -> String {
    const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::new();
    for c in b.chunks(3) {
        let n =
            (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                s.push(A[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

fn scene(body: &str) -> x3d_scene::Scene {
    x3d_scene::parse_str(&format!("<X3D><Scene>{body}</Scene></X3D>")).unwrap()
}

/// Where texture coordinate (0, 0) lands in the atlas for draw 0.
fn origin(s: &x3d_scene::Scene) -> Vec3 {
    s.draws[0].material.texture_matrix.transform_point3(Vec3::ZERO)
}

#[test]
fn a_looping_movie_steps_through_its_frames_with_time() {
    let mut s = scene(&format!(
        "<Shape><Appearance><MovieTexture DEF='Film' loop='true' url='\"{}\"'/></Appearance><Box/></Shape>
         <Transform DEF='Seen'/>",
        gif_url(4)
    ));
    assert!(s.report.is_lossless(), "{}", s.report);
    assert_eq!(s.movies.len(), 1);
    assert_eq!((s.movies[0].cols, s.movies[0].rows), (2, 2));
    assert!(s.draws[0].material.textures.base.is_some());
    // 4 frames of 0.1 s; frame k is cell (k % 2, k / 2), t up.
    let cells = [Vec3::new(0.0, 0.5, 0.0), Vec3::new(0.5, 0.5, 0.0), Vec3::ZERO, Vec3::new(0.5, 0.0, 0.0)];
    for (t, k) in [(0.05, 0), (0.15, 1), (0.25, 2), (0.35, 3), (0.45, 0)] {
        let c = s.advance(t);
        let at = origin(&s);
        assert!((at - cells[k]).length() < 1e-6, "t {t}: {at} (frame {k})");
        let _ = c;
    }
}

#[test]
fn a_movie_waits_for_start_time_and_sends_its_events() {
    let mut s = scene(&format!(
        "<Shape><Appearance><MovieTexture DEF='Film' url='\"{}\"'/></Appearance><Box/></Shape>
         <TimeSensor DEF='Go' cycleInterval='1'/>
         <ROUTE fromNode='Go' fromField='cycleTime' toNode='Film' toField='set_startTime'/>",
        gif_url(3)
    ));
    // Not looping, startTime 0 (long before load): it has played, and holds its last frame.
    s.advance(0.0);
    assert_eq!(s.movies[0].shown, Some(2));
    // startTime now + 1: frame 0 until then, then it plays.
    let start = x3d_scene::runtime::LOAD_TIME + 1.0;
    s.inject("Film", "set_startTime", x3d_scene::runtime::Value::Time(start), 0.5);
    s.advance(0.5);
    assert_eq!(s.movies[0].shown, Some(0));
    assert!(!s.movies[0].active);
    s.advance(1.15);
    assert_eq!(s.movies[0].shown, Some(1));
    assert!(s.movies[0].active);
    s.advance(2.0);
    assert_eq!(s.movies[0].shown, Some(2), "ended on the last frame");
    assert!(!s.movies[0].active);
}

#[test]
fn a_video_file_is_reported_and_drawn_untextured() {
    let s = scene(
        "<Shape><Appearance><MovieTexture url='\"data:video/mp4;base64,AAAAIGZ0eXBpc29t\"'/></Appearance><Box/></Shape>",
    );
    assert!(s.report.approximated.keys().any(|k| k.starts_with("MovieTexture video")), "{:?}", s.report.approximated);
    assert!(s.draws[0].material.textures.base.is_none());
}
