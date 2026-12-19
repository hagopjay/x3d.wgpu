//! # x3d-render
//!
//! A small, readable wgpu renderer for [`x3d_scene`] scenes. On Linux it
//! runs on **Vulkan** (pass `--backend vulkan` to insist); wgpu also speaks
//! Metal, DX12 and GL, and every line here is safe Rust.
//!
//! ```text
//!  .x3d ──x3d_scene::load──▶ Scene ──Renderer::set_scene──▶ GPU buffers
//!                                         │
//!            OrbitCamera + RenderSettings ┴─Renderer::render──▶ texture
//!                                                     │
//!                                   window (viewer) ◀─┴─▶ PNG (headless)
//! ```
//!
//! Start with `examples/hello_triangle.rs`, then read the modules in this
//! order: [`gpu`] → [`uniforms`] → `shaders/scene.wgsl` → [`renderer`] →
//! [`camera`] → [`headless`] → `viewer`.

pub mod abtest;
pub mod aov;
pub mod bench;
pub mod budget;
pub mod camera;
pub mod cluster;
pub mod compute;
pub mod conform;
pub mod cull;
pub mod custom;
pub mod deform;
pub mod diff;
#[cfg(not(target_arch = "wasm32"))]
pub mod disnet;
pub mod environment;
pub mod gauss;
pub mod glass;
pub mod glsl;
pub mod gpu;
pub mod headless;
pub mod occlusion;
pub mod oit;
pub mod particles;
pub mod pathtrace;
pub mod perception;
pub mod pipeline_cache;
pub mod pm;
pub mod points;
pub mod post;
pub mod projectors;
pub mod reflect;
pub mod rendered;
pub mod renderer;
pub mod scripts;
pub mod shadows;
pub mod sky;
pub mod splats;
pub mod temporal;
pub mod textures;
pub mod timing;
pub mod uniforms;
pub mod validation;
pub mod volume;
// 🦀 Conditional compilation: this module only exists with the `window` feature.
#[cfg(feature = "window")]
pub mod viewer;

pub use budget::{Budget, Profile};
pub use camera::OrbitCamera;
pub use gpu::{Backend, Gpu};
pub use headless::{Shot, render_scene, render_sheet};
pub use renderer::{ColorMode, DebugView, RenderSettings, Renderer, ToneMap};
