//! X3DRC 0.1 for x3d.wgpu: a second program reads, writes and watches fields of a scene this one
//! runs, over JSON-RPC on WebSocket or stdio. The wire contract is x3d-cpp's (MIT, Ben Sandbrook:
//! `docs/wiki/reference/x3drc.md`), so its Python client, browser console, MCP adapter and
//! acceptance suite work against this server unchanged.
//!
//! - [`uom`]: node types and fields from the X3D Unified Object Model.
//! - [`value`]: field values, their XML and wire forms, and the checks on writes.
//! - [`world`]: the nodes, paths and current field values the protocol serves.
//! - [`engine`]: x3d-scene's event graph (with ECMAScript Scripts), stepped one tick at a time.
//! - [`policy`]: tokens, roles, the exposed surface and the denylist.
//! - [`server`]: sessions, admission, the submission queue, subscriptions and frames.
//! - [`transport`]: WebSocket, the console page and stdio.

pub mod engine;
pub mod policy;
pub mod server;
pub mod transport;
pub mod uom;
pub mod value;
pub mod world;
