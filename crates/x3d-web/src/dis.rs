//! The DIS show for a page: traffic made in the browser, fed to the scene, and reported back.

use crate::Viewer;
use wasm_bindgen::prelude::*;
use x3d_scene::dis::raid::Doctrine;
use x3d_scene::dis::show::{Show, describe};

#[wasm_bindgen]
impl Viewer {
    /// Start the exercise and raid on the loaded scene. PDU time is the `seconds` given to [`Viewer::frame`].
    pub fn dis_start(&mut self) {
        self.scene.dis_set_clock(0.0, 0.0);
        self.show = Some(Show::default());
    }

    /// Send what is due at `seconds` to the scene (call before `frame`). Returns the PDUs as a JSON array.
    pub fn dis_step(&mut self, seconds: f64) -> String {
        let Some(show) = &mut self.show else { return "[]".into() };
        let mut out = Vec::new();
        for bytes in show.step(seconds) {
            out.extend(describe(&bytes));
            self.scene.dis_receive(&bytes, None);
        }
        // What the scene's own writers (the buoy) sent.
        for p in self.scene.dis_take_outgoing() {
            out.extend(describe(&p.bytes).map(|d| d.replacen('{', "{\"tx\":true,", 1)));
        }
        format!("[{}]", out.join(","))
    }

    /// Every track on the scope and the raid's score, as JSON.
    pub fn dis_board(&self, seconds: f64) -> String {
        self.show.as_ref().map_or_else(|| "null".into(), |s| s.board(&self.scene, seconds))
    }

    pub fn dis_volley(&mut self, on: bool, seconds: f64) {
        if let Some(show) = &mut self.show {
            show.set_doctrine(if on { Doctrine::Volley } else { Doctrine::Layered }, seconds);
        }
    }
}
