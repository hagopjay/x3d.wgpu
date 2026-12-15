//! S8 networking for a page: this viewer as one replica of a shared scene, its ops carried by a relay
//! (`x3dgo relay`, room mode=ops, hagopjay/x3d.go) or any transport that delivers octets in one order.
//!
//! The page owns the socket. It calls [`Viewer::net_join`] with the peer id the relay assigned,
//! [`Viewer::net_edit`] for a local edit (and sends the octets it returns), [`Viewer::net_receive`] for each
//! op the relay delivers (its own come back too, and are ignored), and [`Viewer::net_tick`] once a frame.

use crate::Viewer;
use glam::{Quat, Vec2, Vec3, Vec4};
use wasm_bindgen::prelude::*;
use x3d_scene::net::{Book, Op};
use x3d_scene::runtime::Value;

#[wasm_bindgen]
impl Viewer {
    /// Become replica `id` (the relay's peer id: unique in the room, kept across reconnects).
    pub fn net_join(&mut self, id: u32) {
        if self.net.as_ref().is_none_or(|b| b.id != id) {
            self.net = Some(Book::new(id));
        }
    }

    /// A local edit of a shared field (a DEF the scene's `MetadataString name='sync'` lists). `kind` is
    /// bool, int, float, time, vec2, vec3 (also colours), vec4 or rotation (axis x y z and angle). Returns the
    /// op as octets to send, or an empty array if the edit could not be made.
    pub fn net_edit(&mut self, def: &str, field: &str, kind: &str, values: &[f32], seconds: f64) -> Vec<u8> {
        let Some(book) = self.net.as_mut() else { return Vec::new() };
        // Only DEFs the scene shares are edited and sent (peers refuse the others anyway).
        if !Book::shares(&self.scene, def) {
            return Vec::new();
        }
        let v = |i: usize| values.get(i).copied().unwrap_or(0.0);
        let value = match kind {
            "bool" => Value::Bool(v(0) != 0.0),
            "int" => Value::Int(v(0) as i32),
            "float" => Value::Float(v(0)),
            "time" => Value::Time(f64::from(v(0))),
            "vec2" => Value::Vec2(Vec2::new(v(0), v(1))),
            "vec3" => Value::Vec3(Vec3::new(v(0), v(1), v(2))),
            "vec4" => Value::Vec4(Vec4::new(v(0), v(1), v(2), v(3))),
            "rotation" => {
                Value::Rotation(Quat::from_axis_angle(Vec3::new(v(0), v(1), v(2)).normalize_or(Vec3::Y), v(3)))
            }
            _ => return Vec::new(),
        };
        book.edit(&mut self.scene, def, field, value, seconds).encode().unwrap_or_default()
    }

    /// One op from the relay. Returns false if the octets are not an op.
    pub fn net_receive(&mut self, octets: &[u8]) -> bool {
        let Some(book) = self.net.as_mut() else { return false };
        match Op::decode(octets) {
            Ok(op) => {
                book.receive(&mut self.scene, op);
                true
            }
            Err(_) => false,
        }
    }

    /// Once a frame: counts the tick for lost-op detection.
    pub fn net_tick(&mut self) {
        if let Some(b) = self.net.as_mut() {
            b.check();
        }
    }

    /// {id, applied, overruled, refused, waiting, gaps, digest} as JSON. `digest` covers the shared fields' winning
    /// values and stamps: equal on two pages means they agree on every shared field.
    pub fn net_stats(&self) -> String {
        let Some(b) = self.net.as_ref() else { return "null".into() };
        format!(
            r#"{{"id":{},"applied":{},"overruled":{},"refused":{},"waiting":{},"gaps":{},"digest":"{:016x}"}}"#,
            b.id,
            b.applied,
            b.overruled,
            b.refused,
            b.waiting(),
            b.gaps.len(),
            b.state_digest()
        )
    }
}
