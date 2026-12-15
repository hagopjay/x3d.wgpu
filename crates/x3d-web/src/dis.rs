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

    /// Live mode, for PDUs from a gateway such as `x3dgo disgw` instead of the in-page show: maps the
    /// exercise's absolute DIS timestamps onto the scene clock (`unix_now` is `Date.now() / 1000` at scene
    /// time `seconds`) and stops the show, so the only traffic is the network's.
    pub fn dis_live(&mut self, unix_now: f64, seconds: f64) {
        self.scene.dis_set_clock(unix_now, seconds);
        self.show = None;
    }

    /// Hand the scene one WebSocket message from the gateway: one or more whole PDUs back to back, each
    /// one's length at octets 8-9 of its header. A malformed tail is dropped. Returns the PDUs as JSON, as
    /// `dis_step` does.
    pub fn dis_feed(&mut self, message: &[u8]) -> String {
        let mut out = Vec::new();
        let mut rest = message;
        while rest.len() >= 12 {
            let n = usize::from(u16::from_be_bytes([rest[8], rest[9]]));
            if n < 12 || n > rest.len() {
                break;
            }
            let (pdu, tail) = rest.split_at(n);
            out.extend(describe(pdu));
            self.scene.dis_receive(pdu, None);
            rest = tail;
        }
        format!("[{}]", out.join(","))
    }

    /// What the scene's own writers (an EspduTransform with `networkMode="networkWriter"`) sent since the
    /// last call, back to back, ready to send to the gateway as one binary message. Live mode only: in
    /// show mode `dis_step` reports them.
    pub fn dis_outgoing(&mut self) -> Vec<u8> {
        self.scene.dis_take_outgoing().into_iter().flat_map(|p| p.bytes).collect()
    }

    pub fn dis_volley(&mut self, on: bool, seconds: f64) {
        if let Some(show) = &mut self.show {
            show.set_doctrine(if on { Doctrine::Volley } else { Doctrine::Layered }, seconds);
        }
    }
}
