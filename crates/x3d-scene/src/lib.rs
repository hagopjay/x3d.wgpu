//! # x3d-scene
//!
//! Load the *static, easily convertible* subset of X3D (XML encoding) into
//! flat, GPU-ready data. No GPU code lives here, so this crate builds and
//! tests anywhere.
//!
//! ```no_run
//! let scene = x3d_scene::load("scenes/still_life.x3d")?;
//! println!("{}", scene.report); // what was kept, approximated or skipped
//! for draw in &scene.draws {
//!     println!("{} → {} triangles", draw.mesh.label, draw.mesh.primitive_count());
//! }
//! # Ok::<(), x3d_scene::Error>(())
//! ```
//!
//! ## What's supported
//! | Area | Nodes |
//! |---|---|
//! | Grouping | Transform, Group, StaticGroup, Switch, Collision, Anchor, CAD*, (Billboard, LOD approximated) |
//! | Geometry | Box, Sphere, Cylinder, Cone, IndexedFaceSet, (Indexed)TriangleSet/FanSet/StripSet, (Indexed)QuadSet, ElevationGrid, IndexedLineSet, LineSet, PointSet |
//! | Appearance | Material, UnlitMaterial, TwoSidedMaterial, PhysicalMaterial |
//! | Per-vertex | Coordinate, Color, ColorRGBA, Normal, creaseAngle, ccw, solid |
//! | Environment | DirectionalLight, PointLight, SpotLight, Viewpoint, NavigationInfo.headlight, Background (zenith), Fog |
//! | Reuse | DEF / USE (shared geometry is built once) |
//!
//! Everything else is counted in [`Report`], never silently dropped.

// 🦀 Module tree: each `mod` is a file in src/. `pub mod` is part of the API.
pub mod access;
pub mod browser;
pub mod cubemap;
pub mod dds;
pub mod dis;
#[cfg(feature = "ecmascript")]
pub mod ecmascript;
pub mod envsense;
pub mod error;
pub mod fields;
pub mod follow;
pub mod geo;
pub mod geolod;
pub mod geometry;
pub mod geometry2d;
#[cfg(feature = "gltf")]
pub mod gltfmesh;
pub mod hanim;
pub mod inline;
pub mod interp;
pub mod layering;
pub mod meshfile;
pub mod movie;
pub mod multitex;
pub mod navigate;
pub mod net;
pub mod nurbs;
mod parse;
pub mod physics;
pub mod picking;
pub mod pointer;
pub mod probe;
pub mod projector;
pub mod proto;
pub mod report;
pub mod runtime;
pub mod scene;
#[cfg(feature = "wasm-script")]
pub mod script;
#[cfg(feature = "smart-asset")]
pub mod smart;
pub mod sound;
#[cfg(feature = "gzip")]
pub mod spz;
pub mod support;
pub mod text;
pub mod texture3d;
pub mod volume;

// 🦀 Re-exports: users write `x3d_scene::Scene`, not `x3d_scene::scene::Scene`.
pub use error::{Error, Result};
pub use parse::{LoadOptions, load, load_with, parse_str, parse_str_in, parse_str_with};
pub use report::{Report, Stats};
pub use scene::{
    Aabb, AlphaMode, Anchor, Background, ClipPlane, CubeMap, CubeUpdate, Draw, EmitterShape, Environment, Fog,
    GeneratedCube, Light, LightKind, Link, LodTag, Material, Mesh, ParticleGeometry, ParticleSystem, Pbr, PointStyle,
    Reflection, RenderedTexture, Scene, ScriptBind, ScriptDecl, ScriptField, ShaderSource, SplatCloud, SwitchGuard,
    TextureRef, Textures, Topology, Vertex, VertexAttribute, Viewpoint, Volume3D,
};
pub use texture3d::Texture3D;
pub use volume::Volume;

/// SH coefficients above degree 0 for a degree (0, 3, 8 or 15).
pub fn spz_sh_count(degree: u8) -> usize {
    match degree {
        0 => 0,
        1 => 3,
        2 => 8,
        _ => 15,
    }
}
