//! Walking the X3D XML tree.
//!
//! 🦀 **Lifetimes, for real.** `roxmltree` parses without copying: every
//! `Node<'a, 'input>` borrows from the `Document<'input>`, which borrows
//! from the XML `&'input str`. Our [`Loader`] borrows them too, so the whole
//! walk allocates nothing for names or attribute text. The compiler proves
//! none of those borrows outlive the string.
//!
//! 🦀 **Extension traits.** We can't add methods to `roxmltree::Node`
//! (it's someone else's type), but we *can* define our own trait
//! ([`NodeExt`]) and implement it for their type.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use roxmltree::{Document, Node, NodeId};

mod dis_load;
mod geo_load;

use crate::envsense::{EnvKind, EnvSensor, KeySensor, StringSensor};
use crate::error::{Error, Result};
use crate::fields::FieldValue;
use crate::geometry::{self, IndexError, Parts, Polygons};
use crate::geometry2d;
use crate::pointer::{Drag, DragKind, POINTER_SENSORS, SensorRef};
use crate::runtime::{
    AnimNode, Behaviour, KeyValues, Local, Route, Target, TextureTransform2D, TransformNode, Trs, Value, field_name,
};
use crate::scene::{
    Background, CubeMap, Draw, Environment, Fog, Light, LightKind, LodTag, Material, Mesh, ParticleSystem, Pbr, Scene,
    ShaderSource, SwitchGuard, TextureRef, Textures, Topology, Viewpoint,
};

/// Knobs for loading.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// Segments around Sphere/Cylinder/Cone.
    pub segments: u32,
    /// `true`: a bad Shape fails the whole load. `false` (default): it is
    /// skipped and listed in the report's warnings.
    pub strict: bool,
    /// Also load `Inline`s marked `load='false'` (a browser would load them
    /// later, when a script or sensor asks; a still has no "later").
    pub load_all_inlines: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self { segments: 48, strict: false, load_all_inlines: false }
    }
}

/// Bookkeeping shared by one whole load, across every Inlined file.
#[derive(Debug, Default)]
struct InlineState {
    /// Files being loaded right now, outermost first: a cycle detector.
    stack: Vec<PathBuf>,
    /// Each file is parsed once, however often it's Inlined.
    /// 🦀 `Arc<Scene>`: shared, immutable, cheap to hand out again.
    cache: HashMap<PathBuf, Arc<Scene>>,
    /// Where geospatial coordinates are drawn: decided by the first file that has any, shared by its Inlines
    /// and streamed GeoLOD tiles ([`crate::geo`]).
    geo: Option<crate::geo::GeoFrame>,
}

const MAX_DEPTH: usize = 256;

/// Load an `.x3d` (or gzipped `.x3dz`) file.
pub fn load(path: impl AsRef<Path>) -> Result<Scene> {
    load_with(path, &LoadOptions::default())
}

/// Load a file with options.
pub fn load_with(path: impl AsRef<Path>, opts: &LoadOptions) -> Result<Scene> {
    let path = path.as_ref();
    let path = path.canonicalize().unwrap_or_else(|_| path.to_owned());
    let mut state = InlineState { stack: vec![path.clone()], ..Default::default() };
    load_file(&path, opts, &mut state)
}

/// Load a GeoLOD's child file, drawn in the frame of the scene that streams it in (see [`crate::geolod`]).
pub(crate) fn load_tile(path: &Path, frame: Option<crate::geo::GeoFrame>) -> Result<Scene> {
    let path = path.canonicalize().unwrap_or_else(|_| path.to_owned());
    let mut state = InlineState { stack: vec![path.clone()], geo: frame, ..Default::default() };
    load_file(&path, &LoadOptions::default(), &mut state)
}

fn load_file(path: &Path, opts: &LoadOptions, state: &mut InlineState) -> Result<Scene> {
    let bytes = std::fs::read(path).map_err(|source| Error::Io { path: path.to_owned(), source })?;
    let bytes = maybe_gunzip(bytes, path)?;
    let text = String::from_utf8(bytes).map_err(|_| Error::NotUtf8(path.to_owned()))?;
    parse_inner(&text, opts, path.parent(), state)
}

#[cfg(feature = "gzip")]
fn maybe_gunzip(bytes: Vec<u8>, path: &Path) -> Result<Vec<u8>> {
    use std::io::Read;
    if !bytes.starts_with(&[0x1f, 0x8b]) {
        return Ok(bytes);
    }
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(bytes.as_slice())
        .read_to_end(&mut out)
        .map_err(|source| Error::Io { path: path.to_owned(), source })?;
    Ok(out)
}

#[cfg(not(feature = "gzip"))]
fn maybe_gunzip(bytes: Vec<u8>, path: &Path) -> Result<Vec<u8>> {
    if bytes.starts_with(&[0x1f, 0x8b]) {
        return Err(Error::Invalid {
            node: "file".into(),
            line: 0,
            message: format!("{} is gzipped; build with the `gzip` feature", path.display()),
        });
    }
    Ok(bytes)
}

/// Parse X3D XML text.
///
/// ```
/// let scene = x3d_scene::parse_str(r#"
///   <X3D><Scene>
///     <Shape><Box size='1 2 3'/></Shape>
///   </Scene></X3D>"#).unwrap();
/// assert_eq!(scene.draws.len(), 1);
/// assert_eq!(scene.report.stats.triangles, 12);
/// ```
pub fn parse_str(xml: &str) -> Result<Scene> {
    parse_str_with(xml, &LoadOptions::default())
}

/// Parse text that came from no file: `Inline` and texture urls can't be
/// resolved (there is no folder to look in), and are reported as such.
pub fn parse_str_with(xml: &str, opts: &LoadOptions) -> Result<Scene> {
    parse_inner(xml, opts, None, &mut InlineState::default())
}

/// Parse text as if it were a file in folder `dir`: `Inline` and texture urls are found there (a scene
/// prepared in memory from a file, as a test runner does).
pub fn parse_str_in(xml: &str, dir: &Path, opts: &LoadOptions) -> Result<Scene> {
    parse_inner(xml, opts, Some(dir), &mut InlineState::default())
}

/// One GLB mesh file as a scene: a Shape per material, with its images, whose InlineGeometry reads the
/// handed-over bytes. This is how an `<Inline>` naming a `.glb` (a mesh file, not an X3D file) loads on every
/// host: the desktop hands over the file next to the scene, the browser build whatever the page fetched
/// first. `name` must be distinct per file: images are cached by it.
#[cfg(feature = "gltf")]
fn glb_child_scene(name: &str, bytes: &[u8], opts: &LoadOptions, state: &mut InlineState) -> Result<Scene> {
    let shapes = crate::gltfmesh::shapes(name, bytes).map_err(|message| Error::Invalid {
        node: name.to_owned(),
        line: 1,
        message,
    })?;
    crate::spz::provide(name, bytes.to_vec());
    for (image, bytes) in shapes.images {
        crate::spz::provide(&image, bytes);
    }
    parse_inner(&format!("<X3D version='4.0'><Scene>{}</Scene></X3D>", shapes.xml), opts, None, state)
}

#[cfg(not(feature = "gltf"))]
fn glb_child_scene(name: &str, _: &[u8], _: &LoadOptions, _: &mut InlineState) -> Result<Scene> {
    let message = "this build has no glTF reader (the `gltf` feature)".to_owned();
    Err(Error::Invalid { node: name.to_owned(), line: 1, message })
}

/// [`glb_child_scene`] with default options and a fresh cache, for a runtime Inline reload (`crate::inline`).
pub(crate) fn glb_scene(name: &str, bytes: &[u8]) -> Result<Scene> {
    glb_child_scene(name, bytes, &LoadOptions::default(), &mut InlineState::default())
}

fn parse_inner(xml: &str, opts: &LoadOptions, dir: Option<&Path>, state: &mut InlineState) -> Result<Scene> {
    let head = xml.trim_start();
    if head.starts_with("#X3D") || head.starts_with("#VRML") {
        return Err(Error::Invalid {
            node: "file".into(),
            line: 1,
            message: "this is the ClassicVRML encoding (.x3dv/.wrl); only the XML encoding is supported. \
                      Convert it first (e.g. with castle-model-converter or X_ITE)."
                .into(),
        });
    }
    // PROTO instances become plain X3D first (see `proto.rs`).
    let expanded = crate::proto::expand(xml, dir);
    let xml = expanded.as_ref().map_or(xml, |(text, _)| text.as_str());
    let doc = Document::parse_with_options(xml, roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() })?;
    let scene_el = doc.descendants().find(|n| n.has_tag_name("Scene")).ok_or(Error::NoScene)?;

    let lenient = LenientFields::begin(!opts.strict);
    let mut loader = Loader::new(&doc, opts, dir, state);
    let units = units_of(&doc, &mut loader.scene.report);
    let mut twice: Vec<&str> = loader.redefs.keys().copied().collect();
    twice.sort_unstable();
    for d in twice {
        loader.scene.report.warn(format!(
            "DEF '{d}' names {} nodes: each USE takes the nearest one before it, ROUTEs the last",
            loader.redefs[d].len()
        ));
    }
    // Restores the outer file's angle unit when this file (an Inline's) is done, or fails.
    let _angles = AngleUnit::begin(units.angle);
    let root = Mat4::from_scale(Vec3::splat(units.length as f32));
    if units.length != 1.0 {
        loader.length_unit = units.length as f32;
        loader.scene.nodes[0] =
            crate::runtime::TransformNode { local: crate::runtime::Local::Fixed(root), world: root, parent: None };
        loader.scene.report.approximated(
            "UNIT length: the whole scene is scaled to metres at its root (RigidBody physics and geospatial \
             coordinates are not converted)",
        );
    }
    if units.mass != 1.0 || units.force != 1.0 {
        loader.scene.report.approximated("UNIT mass / force: not applied (physics uses the values as written)");
    }
    if loader.inline.geo.is_none() {
        if let Some((frame, implicit)) = geo_load::initial_frame(&doc) {
            loader.inline.geo = Some(frame);
            if implicit {
                loader.scene.report.approximated(
                    "no GeoOrigin: geospatial coordinates are drawn around the first one, with its up as +Y",
                );
            }
        }
    }
    loader.children(scene_el, root, 0)?;
    loader.wire_routes(&doc);
    // Nodes behind PROTO interfaces join the event graph even when no ROUTE names them, so SAI can reach them.
    if let Some((_, notes)) = &expanded {
        for (def, _) in notes.interfaces.values().flatten() {
            loader.anim_node(def);
        }
    }
    loader.count_silent_drops(scene_el);
    loader.finish_dis(&doc);
    let mut scene = loader.finish();
    for e in lenient.take() {
        match e {
            Error::Field { .. } => scene.report.warn(format!("{e}; the field keeps its default")),
            e => scene.report.warn(e.to_string()),
        }
    }
    drop(lenient);
    // The tiles the first viewpoint needs are loaded now, so a still shows them; later ones stream.
    if scene.has_geo_lods() {
        scene.step_geo_lods(true);
    }
    // MovieTextures show their frame for the moment of loading.
    if !scene.movies.is_empty() {
        scene.step_movies(crate::runtime::LOAD_TIME);
        // Their first events go out with the first frame.
        for m in &mut scene.movies {
            (m.announce, m.active) = (true, false);
        }
    }
    // A first placement for Layouts and screen text; hosts call `set_viewport` with the real window.
    if scene.has_layouts() {
        scene.set_viewport(1280, 720);
    }
    if let Some((_, notes)) = expanded {
        scene.report.stats.proto_instances = notes.expanded;
        scene.proto_fields = notes.interfaces;
        for p in notes.problems {
            scene.report.warn(format!("PROTO: {p}"));
        }
    }
    Ok(scene)
}

thread_local! {
    /// Field values that did not parse during a non-strict load, collected instead of ending it.
    static FIELD_ERRORS: std::cell::RefCell<Option<Vec<Error>>> = const { std::cell::RefCell::new(None) };
}

/// SFFloat and MFFloat fields that hold angles, which a `UNIT category='angle'` converts
/// (SFRotation and MFRotation convert as they parse, in `fields`). Only values written in the
/// file are converted: the defaults are radians already.
fn angle_field(node: &str, field: &str) -> bool {
    match field {
        "creaseAngle" | "beamWidth" | "cutOffAngle" | "startAngle" | "endAngle" | "minAngle" | "maxAngle"
        | "axis1Angle" | "axis2Angle" | "axis3Angle" | "diskAngle" | "skyAngle" | "groundAngle" | "coneInnerAngle"
        | "coneOuterAngle" => true,
        // OrthoViewpoint's and TextureProjectorParallel's fieldOfView is a rectangle, in lengths.
        "fieldOfView" => !node.starts_with("Ortho") && node != "TextureProjectorParallel",
        "rotation" => node == "TextureTransform",
        "offset" => node == "CylinderSensor",
        "angle" => node == "ConeEmitter",
        _ => false,
    }
}

/// The `<unit>` statements in a file's `<head>` (19775-1 4.3.6 and 7.2.5.5): a factor from each
/// category's unit to the base unit (metre, radian, kilogram, newton), 1 for those not named.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Units {
    length: f64,
    angle: f64,
    mass: f64,
    force: f64,
}

fn units_of(doc: &Document, report: &mut crate::report::Report) -> Units {
    let mut u = Units { length: 1.0, angle: 1.0, mass: 1.0, force: 1.0 };
    let mut seen = HashSet::new();
    let head = doc.root_element().children().find(|c| c.has_tag_name("head"));
    for n in head.into_iter().flat_map(|h| h.children()).filter(|c| c.has_tag_name("unit")) {
        let category = n.attribute("category").unwrap_or_default();
        let name = n.attribute("name").unwrap_or_default();
        let factor = n.attribute("conversionFactor").and_then(|t| crate::fields::double(t.trim()).ok());
        let slot = match category {
            "length" => &mut u.length,
            "angle" => &mut u.angle,
            "mass" => &mut u.mass,
            "force" => &mut u.force,
            other => {
                report.warn(format!("UNIT '{name}': category '{other}' is not angle, force, length or mass"));
                continue;
            }
        };
        let Some(factor) = factor.filter(|f| *f > 0.0) else {
            report.warn(format!("UNIT '{name}' ({category}): conversionFactor must be a positive number"));
            continue;
        };
        if !seen.insert(category) {
            report.warn(format!("UNIT: a second '{category}' unit ('{name}') is ignored"));
            continue;
        }
        *slot = factor;
    }
    u
}

/// While one is alive, a field whose text does not parse (`size='1 NaN 1'`, `translation='1 2'`)
/// keeps its default and becomes a warning, as X3D browsers treat a bad value, rather than an
/// error that drops the whole file: one typo in a Transform used to lose the scene. Strict loads
/// keep the error. Nested loads (Inline) collect their own and give the outer list back on drop.
struct LenientFields(Option<Vec<Error>>);

/// The angle unit of the file being read, put back as it was on drop (see [`crate::fields::angle_unit`]).
struct AngleUnit(f64);

impl AngleUnit {
    fn begin(k: f64) -> Self {
        Self(crate::fields::set_angle_unit(k))
    }
}

impl Drop for AngleUnit {
    fn drop(&mut self) {
        crate::fields::set_angle_unit(self.0);
    }
}

impl LenientFields {
    fn begin(on: bool) -> Self {
        Self(FIELD_ERRORS.with_borrow_mut(|sink| std::mem::replace(sink, on.then(Vec::new))))
    }
    fn take(&self) -> Vec<Error> {
        FIELD_ERRORS.with_borrow_mut(|sink| sink.as_mut().map(std::mem::take).unwrap_or_default())
    }
}

impl Drop for LenientFields {
    fn drop(&mut self) {
        let outer = self.0.take();
        FIELD_ERRORS.with_borrow_mut(|sink| *sink = outer);
    }
}

// ---------------------------------------------------------------------------
// Small helpers on roxmltree nodes
// ---------------------------------------------------------------------------

/// 🦀 An extension trait: our methods on someone else's type.
trait NodeExt {
    fn name(&self) -> &str;
    fn line(&self) -> u32;
    /// `Ok(None)` if the attribute is absent, `Err` if it doesn't parse.
    fn field<T: FieldValue>(&self, field: &str) -> Result<Option<T>>;
    fn field_or<T: FieldValue>(&self, field: &str, default: T) -> Result<T> {
        Ok(self.field(field)?.unwrap_or(default))
    }
    fn invalid(&self, message: impl Into<String>) -> Error;
    fn label(&self) -> String;
}

impl NodeExt for Node<'_, '_> {
    fn name(&self) -> &str {
        self.tag_name().name()
    }
    fn line(&self) -> u32 {
        self.document().text_pos_at(self.range().start).row
    }
    fn field<T: FieldValue>(&self, field: &str) -> Result<Option<T>> {
        let Some(text) = self.attribute(field) else { return Ok(None) };
        match T::parse_field(text) {
            Ok(v) => {
                let k = crate::fields::angle_unit();
                Ok(Some(if k != 1.0 && angle_field(self.name(), field) { v.in_angle_unit(k as f32) } else { v }))
            }
            Err(source) => {
                let e =
                    Error::Field { node: self.name().to_owned(), field: field.to_owned(), line: self.line(), source };
                // A non-strict load keeps going with the field's default (see `LenientFields`).
                FIELD_ERRORS.with_borrow_mut(|sink| match sink {
                    Some(list) => {
                        list.push(e);
                        Ok(None)
                    }
                    None => Err(e),
                })
            }
        }
    }
    fn invalid(&self, message: impl Into<String>) -> Error {
        Error::Invalid { node: self.name().to_owned(), line: self.line(), message: message.into() }
    }
    fn label(&self) -> String {
        match self.attribute("DEF") {
            Some(def) => format!("{} \"{def}\"", self.name()),
            None => format!("{} (line {})", self.name(), self.line()),
        }
    }
}

/// The field a child node fills when it names none (X3D's default containerField).
fn default_container(name: &str) -> &'static str {
    match name {
        "Appearance" => "appearance",
        "FontStyle" | "ScreenFontStyle" => "fontStyle",
        "Coordinate" | "CoordinateDouble" | "GeoCoordinate" => "coord",
        "Color" | "ColorRGBA" => "color",
        "Normal" => "normal",
        "TextureCoordinate"
        | "TextureCoordinate3D"
        | "TextureCoordinate4D"
        | "TextureCoordinateGenerator"
        | "MultiTextureCoordinate" => "texCoord",
        "TextureTransform" => "textureTransform",
        "TextureProperties" => "textureProperties",
        "LineProperties" => "lineProperties",
        "FillProperties" => "fillProperties",
        "AcousticProperties" => "acousticProperties",
        n if n.ends_with("Material") => "material",
        n if n.ends_with("Texture") || n.ends_with("Texture3D") => "texture",
        "Box" | "Sphere" | "Cone" | "Cylinder" | "Text" | "ElevationGrid" | "GeoElevationGrid" | "Extrusion"
        | "PointSet" | "LineSet" => "geometry",
        n if n.contains("FaceSet") || n.contains("TriangleSet") || n.contains("QuadSet") || n.ends_with("2D") => {
            "geometry"
        }
        n if n.contains("LineSet") || n.contains("Triangle") => "geometry",
        _ => "children",
    }
}

/// Child *elements* only (skips text, comments, and metadata nodes).
fn elements<'a, 'i>(n: Node<'a, 'i>) -> impl Iterator<Item = Node<'a, 'i>> {
    n.children().filter(|c| c.is_element() && !c.tag_name().name().starts_with("Metadata"))
}

/// Is an element named `name` a node (rather than a statement such as ROUTE or IMPORT, or a
/// prototype's `field` or `IS`)? Used where the position of a child among its siblings matters.
fn is_node(name: &str) -> bool {
    !matches!(
        name,
        "ROUTE"
            | "IMPORT"
            | "EXPORT"
            | "IS"
            | "connect"
            | "field"
            | "fieldValue"
            | "ProtoDeclare"
            | "ExternProtoDeclare"
            | "ProtoInterface"
            | "ProtoBody"
            | "component"
            | "unit"
            | "meta"
    )
}

/// Sensors made where they stand (their box, or what they watch, is in their parent's space).
const ENV_SENSORS: &[&str] =
    &["ProximitySensor", "GeoProximitySensor", "VisibilitySensor", "TransformSensor", "KeySensor", "StringSensor"];

/// Grouping nodes we treat as plain groups.
const GROUPS: &[&str] =
    &["Group", "StaticGroup", "Collision", "Anchor", "CADAssembly", "CADLayer", "CADPart", "CADFace"];

/// Nodes that only matter for animation or interaction.
/// The solid a Box, Sphere, Cylinder or Cone describes (a RigidBody's `massDensityModel`), also inside a Shape.
fn solid(n: Node) -> Result<Option<crate::physics::ColliderShape>> {
    use crate::physics::ColliderShape;
    Ok(Some(match n.name() {
        "Box" => ColliderShape::Box { size: n.field_or("size", Vec3::splat(2.0))? },
        "Sphere" => ColliderShape::Sphere { radius: n.field_or("radius", 1.0)? },
        "Cylinder" => {
            ColliderShape::Cylinder { radius: n.field_or("radius", 1.0)?, height: n.field_or("height", 2.0)? }
        }
        "Cone" => ColliderShape::Cone { radius: n.field_or("bottomRadius", 1.0)?, height: n.field_or("height", 2.0)? },
        "Shape" => match elements(n).find(|g| !g.has_tag_name("Appearance")) {
            Some(g) => return solid(g),
            None => return Ok(None),
        },
        _ => return Ok(None),
    }))
}

fn is_behaviour(name: &str) -> bool {
    const SUFFIXES: &[&str] =
        &["Sensor", "Interpolator", "Sequencer", "Trigger", "Filter", "Toggle", "Chaser", "Damper"];
    matches!(name, "Script" | "ROUTE" | "TimeSensor") || SUFFIXES.iter().any(|s| name.ends_with(s))
}

/// Texture nodes (but not TextureProperties / TextureTransform / TextureCoordinate).
fn is_cube_map(name: &str) -> bool {
    matches!(name, "ComposedCubeMapTexture" | "ImageCubeMapTexture" | "GeneratedCubeMapTexture")
}

/// A texture's picture (inline bytes, or its file).
fn decode(t: &TextureRef) -> Option<image::RgbaImage> {
    let img = match &t.inline {
        Some(bytes) => image::load_from_memory(bytes),
        None => image::open(&t.path),
    };
    img.ok().map(|i| i.to_rgba8())
}

/// A picture made at load, kept inline as PNG (named `<prefix>:<hash>`).
fn inline_png(img: &image::RgbaImage, prefix: &str, repeat: bool) -> Option<TextureRef> {
    let mut bytes = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png).ok()?;
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    Some(TextureRef {
        path: PathBuf::from(format!("{prefix}:{:016x}", h.finish())),
        repeat_s: repeat,
        repeat_t: repeat,
        mirror: [false; 2],
        inline: Some(bytes.into()),
        nearest: false,
    })
}

/// The nodes that can give a geometry its texture coordinates.
const TEXCOORD_NODES: &[&str] = &[
    "TextureCoordinate",
    "TextureCoordinate3D",
    "TextureCoordinate4D",
    "TextureCoordinateGenerator",
    "MultiTextureCoordinate",
];

/// Ids of the textures the renderer draws into (GeneratedCubeMapTexture, RenderedTexture). 🦀 One
/// counter for the whole process: Inlined files are parsed by their own parsers, and their targets
/// must not be mistaken for ours.
static NEXT_TARGET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn is_texture(name: &str) -> bool {
    name.ends_with("Texture") || name.ends_with("Texture3D") || name == "ImageTextureAtlas"
}

/// Nodes that carry no picture at all.
fn is_silent(name: &str) -> bool {
    matches!(
        name,
        "WorldInfo"
            | "ProtoDeclare"
            | "ExternProtoDeclare"
            | "IMPORT"
            | "EXPORT"
            | "IS"
            | "connect"
            | "field"
            | "fieldValue"
    )
}

// ---------------------------------------------------------------------------
// The loader
// ---------------------------------------------------------------------------

/// 🦀 Two lifetimes: `'a` for borrows of the document, `'i` for the input
/// text the document itself borrows. `'i: 'a` ("'i outlives 'a") is implied.
/// The `&'a mut InlineState` is *lent* to us by the caller; an Inline lends
/// it on again (a "reborrow") to the nested load, then gets it back.
struct Loader<'a, 'i> {
    /// Every DEF by name, the last of a name winning (ROUTEs and SAI use this one).
    defs: HashMap<&'a str, Node<'a, 'i>>,
    /// Names DEFed more than once, with every such node in document order: a USE takes the
    /// nearest one before it (19775-1 4.4.3).
    redefs: HashMap<&'a str, Vec<Node<'a, 'i>>>,
    opts: &'a LoadOptions,
    /// The folder the scene came from: Inline and texture urls are relative to it.
    dir: Option<&'a Path>,
    inline: &'a mut InlineState,
    scene: Scene,
    /// This file's `UNIT category='length'` factor to metres (1 without one): the scene root is
    /// scaled by it, so an Inline (whose file has its own units) is placed with its inverse.
    length_unit: f32,
    /// MultiTextureCoordinate's sets past the first, bound to the faces by `finish_polygons` and taken by
    /// `polygon_mesh` (with each set's generator mode).
    pending_sets: Vec<(geometry::Binding<Vec3>, Option<crate::scene::TexGenMode>)>,
    /// Geometry node → its mesh, so `USE`d geometry is built once.
    /// `None` = unsupported geometry (remembered so we report it once).
    meshes: HashMap<NodeId, Option<Arc<Mesh>>>,
    seen_navigation: bool,
    seen_background: bool,
    seen_fog: bool,
    /// The LOD levels we are inside right now.
    lod: Vec<LodTag>,
    /// The light scopes we are inside right now.
    scopes: Vec<u32>,
    /// The ClipPlanes that cut what we are inside right now ([`Scene::clip_planes`]).
    clips: Vec<u32>,
    /// The LocalFogs around what we are inside right now (the innermost wins).
    local_fogs: Vec<u32>,
    /// Each GeneratedCubeMapTexture node's [`crate::scene::GeneratedCube::id`].
    generated_cubes: HashMap<roxmltree::NodeId, u32>,
    /// Each RenderedTexture node's [`crate::scene::RenderedTexture::id`] and texture.
    rendered_ids: HashMap<NodeId, TextureRef>,
    /// RenderedTextures whose viewpoint and excludeNodes are settled once the whole scene is read:
    /// (index in `Scene::rendered_textures`, the viewpoint's DEF, the excluded nodes).
    rendered_pending: Vec<(usize, Option<&'a str>, Vec<NodeId>)>,
    /// Each 3D texture node's index in `Scene::textures_3d` (DEF/USE share it).
    textures_3d: HashMap<NodeId, u32>,
    /// The 3D textures shapes show, by `Scene::textures_3d` index: one shared copy each.
    volumes_3d: HashMap<u32, crate::scene::Volume3D>,
    /// The ViewpointGroups we are inside: (description, displayed).
    viewpoint_groups: Vec<(String, bool)>,
    /// The Anchors we are inside ([`Scene::anchors`]), innermost last.
    anchors: Vec<u32>,
    /// The layer we are in (0 outside a LayerSet), and the Layouts we are inside ([`Scene::layouts`]).
    layer: u32,
    layouts: Vec<u32>,
    seen_layer_set: bool,
    /// Collision groups: (transform node, box centre, box size in its space, enabled), made into
    /// sensors when a ROUTE reads them.
    collisions: HashMap<NodeId, (u32, Vec3, Vec3, bool)>,
    /// NavigationInfo `avatarSize[0]`: how near the viewer may come before it collides.
    avatar_radius: f32,
    /// The pointing-device sensors around us, outermost first.
    sensors: Vec<SensorRef>,

    // --- for animation ---
    /// The transform node we are inside (`Scene::nodes`); the root is 0.
    node_stack: Vec<u32>,
    /// Animated Switches we are inside.
    switch_guards: Vec<SwitchGuard>,
    /// DEF names some ROUTE writes to: only those Switches stay dynamic.
    route_targets: HashSet<&'a str>,
    /// DEF names some ROUTE writes `visible` to: only those keep hidden children.
    visible_targets: HashSet<&'a str>,
    /// X3D node → the pseudo-switches its `visible` events flip.
    visibility: HashMap<NodeId, Vec<u32>>,
    /// (Appearance, lines-or-points) → index into `Scene::materials`.
    material_ids: HashMap<(Option<NodeId>, bool), u32>,
    /// Which scene parts each X3D node turned into, for ROUTE targets.
    users: HashMap<NodeId, Vec<u32>>,
    /// GaussianSplats node → its index in `Scene::splats`, for Script binds.
    splat_of: HashMap<NodeId, u32>,
    /// Label → its index in `Scene::labels` (S7).
    label_ids: HashMap<crate::scene::Label, u32>,
    texture_transforms: HashMap<NodeId, (Vec<u32>, TextureTransform2D)>,
    texture_transforms_3d: HashMap<NodeId, (Vec<u32>, crate::runtime::TextureTransform3D)>,
    /// X3D node → its node in `Scene::animation`.
    anim_ids: HashMap<NodeId, u32>,
    /// Inline element → its slots in `Scene::inlines` (one per place it is used).
    inline_slots: HashMap<NodeId, Vec<u32>>,
    /// ComposedShader node → index into `Scene::shaders`.
    shader_ids: HashMap<NodeId, u32>,
    /// RigidBody, joint and RigidBodyCollection nodes → their place in `Scene::physics`, for ROUTEs.
    physics_ids: HashMap<NodeId, crate::physics::Part>,
    /// Each collidable node's id ([`crate::physics::Collider::collidable`]), by node.
    collidable_ids: HashMap<NodeId, u32>,
    /// Each RigidBodyCollection `collider` (a CollisionCollection) and the collection it belongs to.
    collision_collections: HashMap<NodeId, u32>,
    /// Each CollisionSensor's index in `Scene::collision_sensors`, and the CollisionCollection it watches.
    sensor_ids: HashMap<NodeId, u32>,
    sensor_colliders: Vec<(usize, Option<NodeId>)>,
    /// TransformSensors and their `targetObject` elements, placed once every node is drawn.
    sensor_targets: Vec<(u32, NodeId)>,
    /// Polygon geometry → its morph in `Scene::morphs` (a skin and a ROUTE may both want one).
    morph_ids: HashMap<NodeId, u32>,
    /// The HAnimHumanoids we are inside, each with the joints found so far: (joint, transform node, world).
    humanoids: Vec<Vec<(Node<'a, 'i>, u32, Mat4)>>,
    /// HAnimDisplacer → (skin, displacer) in `Scene::skins`; HAnimMotion → `Scene::motions`.
    displacer_ids: HashMap<NodeId, (u32, u32)>,
    motion_ids: HashMap<NodeId, u32>,
    /// FontLibrary fonts, loaded the first time a FontStyle names a family that is not built in.
    fonts: Option<Vec<crate::text::LoadedFont>>,
    font_libraries: Vec<Node<'a, 'i>>,
    /// HAnimPose → its index in `Scene::poses`.
    pose_ids: HashMap<NodeId, u32>,
    /// DEF names some pick sensor lists in its `pickTarget`, and the draws each such node became.
    pick_targets: HashSet<&'a str>,
    pick_draws: HashMap<NodeId, Vec<u32>>,
    /// The PickableGroups we are inside: (pickable, objectType); and, per draw under one, the innermost's.
    pickables: Vec<(bool, Vec<String>)>,
    draw_pick: HashMap<u32, (bool, Vec<String>)>,
    /// Each PickableGroup's draws (one range per use) and its `pickable` at load.
    pickable_ranges: HashMap<NodeId, Vec<(u32, u32, bool)>>,
    /// Pick sensors (event-graph node, element), given their targets once every node is drawn.
    pick_sensors: Vec<(u32, Node<'a, 'i>)>,
    /// The first viewpoint was a GeoViewpoint: navigation speed is scaled by this (its elevation / 10).
    geo_speed: Option<f32>,
    /// GeoLOD node → its index in `Scene::geo_lods`.
    geo_lod_ids: HashMap<NodeId, u32>,
    /// ShaderProgram → its own fields (they live in its ProgramShader's entry in `Scene::shaders`).
    program_fields: HashMap<NodeId, Vec<(String, u32)>>,
    /// MovieTexture → its index in `Scene::movies` and its atlas.
    movie_ids: HashMap<NodeId, (u32, TextureRef)>,
    /// EspduTransform, radio PDU node, DISEntityManager → its index in `Scene::dis`.
    espdu_ids: HashMap<NodeId, u32>,
    radio_ids: HashMap<NodeId, u32>,
    manager_ids: HashMap<NodeId, u32>,
}

impl<'a, 'i> Loader<'a, 'i> {
    fn new(doc: &'a Document<'i>, opts: &'a LoadOptions, dir: Option<&'a Path>, inline: &'a mut InlineState) -> Self {
        // Index every DEF in the document up front.
        let mut all: HashMap<&'a str, Vec<Node<'a, 'i>>> = HashMap::new();
        for n in doc.descendants() {
            if let Some(d) = n.attribute("DEF") {
                all.entry(d).or_default().push(n);
            }
        }
        let defs = all.iter().map(|(d, v)| (*d, *v.last().expect("one at least"))).collect();
        let redefs: HashMap<&'a str, Vec<Node<'a, 'i>>> = all.into_iter().filter(|(_, v)| v.len() > 1).collect();
        let mut scene = Scene { headlight: true, ..Default::default() };
        scene.nodes.push(TransformNode::root());
        // ROUTE targets get event-graph nodes; so do DEFs a scene shares over the network (S8, a project
        // extension): <MetadataString name='sync' value='"A" "B"'/> names them, and net.rs edits them.
        let mut route_targets: HashSet<&'a str> =
            doc.descendants().filter(|n| n.has_tag_name("ROUTE")).filter_map(|n| n.attribute("toNode")).collect();
        for m in doc.descendants().filter(|n| n.has_tag_name("MetadataString") && n.attribute("name") == Some("sync")) {
            let v = m.attribute("value").unwrap_or_default();
            route_targets.extend(v.split('"').skip(1).step_by(2).filter(|d| !d.is_empty()));
        }
        let visible_targets = doc
            .descendants()
            .filter(|n| n.has_tag_name("ROUTE") && n.attribute("toField").is_some_and(|f| field_name(f) == "visible"))
            .filter_map(|n| n.attribute("toNode"))
            .collect();
        Self {
            defs,
            redefs,
            opts,
            dir,
            inline,
            scene,
            length_unit: 1.0,
            meshes: HashMap::new(),
            seen_navigation: false,
            seen_background: false,
            seen_fog: false,
            lod: Vec::new(),
            scopes: Vec::new(),
            clips: Vec::new(),
            local_fogs: Vec::new(),
            generated_cubes: HashMap::new(),
            rendered_ids: HashMap::new(),
            rendered_pending: Vec::new(),
            textures_3d: HashMap::new(),
            volumes_3d: HashMap::new(),
            viewpoint_groups: Vec::new(),
            anchors: Vec::new(),
            layer: 0,
            layouts: Vec::new(),
            seen_layer_set: false,
            collisions: HashMap::new(),
            avatar_radius: 0.25,
            sensors: Vec::new(),
            node_stack: vec![0],
            switch_guards: Vec::new(),
            route_targets,
            visible_targets,
            visibility: HashMap::new(),
            splat_of: HashMap::new(),
            label_ids: HashMap::new(),
            material_ids: HashMap::new(),
            users: HashMap::new(),
            texture_transforms: HashMap::new(),
            texture_transforms_3d: HashMap::new(),
            anim_ids: HashMap::new(),
            inline_slots: HashMap::new(),
            shader_ids: HashMap::new(),
            physics_ids: HashMap::new(),
            collidable_ids: HashMap::new(),
            collision_collections: HashMap::new(),
            sensor_ids: HashMap::new(),
            sensor_colliders: Vec::new(),
            sensor_targets: Vec::new(),
            morph_ids: HashMap::new(),
            humanoids: Vec::new(),
            displacer_ids: HashMap::new(),
            motion_ids: HashMap::new(),
            pose_ids: HashMap::new(),
            fonts: None,
            font_libraries: doc.descendants().filter(|n| n.has_tag_name("FontLibrary")).collect(),
            pending_sets: Vec::new(),
            pick_targets: doc
                .descendants()
                // RenderedTexture excludeNodes are found the same way.
                .filter(|n| matches!(n.attribute("containerField"), Some("pickTarget" | "excludeNodes")))
                .filter_map(|n| n.attribute("USE").or_else(|| n.attribute("DEF")))
                .collect(),
            pick_draws: HashMap::new(),
            geo_speed: None,
            geo_lod_ids: HashMap::new(),
            program_fields: HashMap::new(),
            movie_ids: HashMap::new(),
            espdu_ids: HashMap::new(),
            radio_ids: HashMap::new(),
            manager_ids: HashMap::new(),
            pickables: Vec::new(),
            draw_pick: HashMap::new(),
            pickable_ranges: HashMap::new(),
            pick_sensors: Vec::new(),
        }
    }

    /// The transform node we are inside.
    fn node(&self) -> u32 {
        *self.node_stack.last().expect("the root node is never popped")
    }

    /// The sensors around us, nearest level first (in document order within a level).
    fn nearest_sensors(&self) -> Vec<SensorRef> {
        let mut v = self.sensors.clone();
        v.sort_by_key(|r| std::cmp::Reverse(r.level));
        v
    }

    /// Remember that X3D node `n` became scene part `id` (for ROUTEs).
    fn used_as(&mut self, n: Node<'a, 'i>, id: u32) {
        self.users.entry(n.id()).or_default().push(id);
    }

    /// Follow `USE='name'` to the node that `DEF`ined it.
    fn resolve(&self, n: Node<'a, 'i>) -> Result<Node<'a, 'i>> {
        let Some(name) = n.attribute("USE") else { return Ok(n) };
        // A name DEFed twice: the nearest DEF before this USE (or, for a USE ahead of every DEF,
        // which X3D does not allow, the first).
        if let Some(all) = self.redefs.get(name) {
            let at = n.range().start;
            return Ok(all.iter().rev().find(|d| d.range().start < at).copied().unwrap_or(all[0]));
        }
        self.defs.get(name).copied().ok_or_else(|| Error::MissingDef(name.to_owned()))
    }

    /// A primitive's size, which X3D wants above 0: a negative one would turn the shape inside out
    /// (normals in, faces culled from outside), so it is taken as its size, with a warning.
    fn length_of(&mut self, g: Node<'a, 'i>, field: &str, default: f32) -> Result<f32> {
        let v: f32 = g.field_or(field, default)?;
        if v < 0.0 {
            self.scene.report.warn(format!("{}: {field}='{v}' is negative; {} is drawn", g.label(), -v));
        }
        Ok(v.abs())
    }

    /// [`Self::length_of`] for a Box's three sizes.
    fn size_of(&mut self, g: Node<'a, 'i>, field: &str, default: Vec3) -> Result<Vec3> {
        let v: Vec3 = g.field_or(field, default)?;
        if v.cmplt(Vec3::ZERO).any() {
            self.scene.report.warn(format!(
                "{}: {field}='{} {} {}' has a negative size; its sizes are drawn",
                g.label(),
                v.x,
                v.y,
                v.z
            ));
        }
        Ok(v.abs())
    }

    /// A USE whose DEF is missing, in a non-strict load: it is left out with a warning, as a
    /// browser would, rather than ending the load.
    fn skip_missing_use(&self, n: Node<'a, 'i>) -> bool {
        let Some(name) = n.attribute("USE") else { return false };
        if self.opts.strict || self.defs.contains_key(name) {
            return false;
        }
        // Reported with the field errors (`LenientFields`), which a `&self` can reach.
        let e = n.invalid(format!("USE='{name}' has no matching DEF; left out"));
        FIELD_ERRORS.with_borrow_mut(|sink| sink.as_mut().map(|list| list.push(e))).is_some()
    }

    /// The first child element (USE resolved) whose name is in `names`.
    fn child(&self, n: Node<'a, 'i>, names: &[&str]) -> Result<Option<Node<'a, 'i>>> {
        for c in elements(n) {
            if names.contains(&c.name()) {
                if self.skip_missing_use(c) {
                    return Ok(None);
                }
                return self.resolve(c).map(Some);
            }
        }
        Ok(None)
    }

    fn children(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        // A group holding a scoped (global='false') light opens a scope:
        // that light reaches only draws inside this group.
        let scoped = elements(n).filter_map(|c| self.resolve(c).ok()).any(|c| {
            let default_global = !c.has_tag_name("DirectionalLight");
            matches!(
                c.name(),
                "DirectionalLight" | "PointLight" | "SpotLight" | "TextureProjector" | "TextureProjectorParallel"
            ) && !c.field_or("global", default_global).unwrap_or(default_global)
        });
        if scoped {
            self.scopes.push(self.scene.light_scopes);
            self.scene.light_scopes += 1;
        }
        // Pointing-device sensors sense the geometry of their siblings (and everything below them);
        // ClipPlanes cut them.
        let outer = self.sensors.len();
        let outer_clips = self.clips.len();
        let outer_fogs = self.local_fogs.len();
        let found: Vec<_> = elements(n).filter_map(|c| self.resolve(c).ok()).collect();
        for c in found {
            if c.has_tag_name("ClipPlane") {
                let plane = crate::scene::ClipPlane {
                    plane: c.field_or("plane", glam::Vec4::new(0.0, 1.0, 0.0, 0.0))?,
                    node: self.node(),
                    enabled: c.field_or("enabled", true)?,
                };
                if plane.enabled {
                    self.clips.push(self.scene.clip_planes.len() as u32);
                }
                self.scene.clip_planes.push(plane);
            } else if c.has_tag_name("LocalFog") {
                // 19775-1 24.4.3: it fogs its siblings and what is below them, in place of the Fog.
                let range: f32 = c.field_or("visibilityRange", 0.0)?;
                if c.field_or("enabled", true)? && range > 0.0 {
                    let kind = c.attribute("fogType").unwrap_or("LINEAR").trim().trim_matches('"').to_ascii_uppercase();
                    self.local_fogs.push(self.scene.local_fogs.len() as u32);
                    self.scene.local_fogs.push(Fog {
                        color: c.field_or("color", Vec3::ONE)?,
                        exponential: kind.starts_with("EXPONENTIAL"),
                        visibility_range: range,
                    });
                }
            } else if POINTER_SENSORS.contains(&c.name()) {
                if let Some(id) = self.anim_node_of(c, c.attribute("DEF").unwrap_or_default()) {
                    self.sensors.push(SensorRef { id, level: depth as u32 });
                }
            } else if crate::picking::PICK_SENSORS.contains(&c.name()) {
                // Their geometry is in the space of the group they sit in; their targets are found at the end.
                if let Some(id) = self.anim_node_of(c, c.attribute("DEF").unwrap_or_default()) {
                    self.pick_sensors.push((id, c));
                }
            } else if ENV_SENSORS.contains(&c.name()) {
                // Their box is in the space of the group they sit in: made here, where we know it.
                self.anim_node_of(c, c.attribute("DEF").unwrap_or_default());
            }
        }
        // A Collision's proxy only collides (it is read by the Collision itself).
        let result = elements(n)
            .filter(|c| c.attribute("containerField") != Some("proxy") && !hanim_skips(n, *c))
            .try_for_each(|c| self.visit(c, world, depth + 1));
        self.sensors.truncate(outer);
        self.clips.truncate(outer_clips);
        self.local_fogs.truncate(outer_fogs);
        if scoped {
            self.scopes.pop();
        }
        result
    }

    fn visit(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        // One nesting level costs a few frames, and `visit_node`'s is large in an unoptimised build (about 25 KB),
        // so MAX_DEPTH levels would overflow a 2 MB thread (libtest's default) near level 80. Grow the stack on
        // the heap when it runs low instead. wasm32 cannot, and its optimised web build has small frames.
        #[cfg(not(target_arch = "wasm32"))]
        return stacker::maybe_grow(256 * 1024, 2 * 1024 * 1024, || self.visit_here(n, world, depth));
        #[cfg(target_arch = "wasm32")]
        self.visit_here(n, world, depth)
    }

    fn visit_here(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        // A pick sensor's target: remember the draws it becomes (every time it is USEd).
        let target = self.resolve(n).ok().filter(|t| t.attribute("DEF").is_some_and(|d| self.pick_targets.contains(d)));
        let Some(target) = target else { return self.visit_unpicked(n, world, depth) };
        let first = self.scene.draws.len() as u32;
        let result = self.visit_unpicked(n, world, depth);
        let last = self.scene.draws.len() as u32;
        self.pick_draws.entry(target.id()).or_default().extend(first..last);
        result
    }

    fn visit_unpicked(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        if depth > MAX_DEPTH {
            if self.opts.strict {
                return Err(Error::TooDeep(MAX_DEPTH));
            }
            let w = format!("nodes nested deeper than {MAX_DEPTH} levels are left out");
            if !self.scene.report.warnings.contains(&w) {
                self.scene.report.warn(w);
            }
            return Ok(());
        }
        if self.skip_missing_use(n) {
            return Ok(());
        }
        let used = n;
        let n = self.resolve(n)?;
        // A USE inside the node it names would draw itself forever (X3D forbids it).
        if used != n && used.ancestors().any(|a| a == n) {
            if self.opts.strict {
                return Err(used.invalid(format!(
                    "USE='{}' is inside its own DEF (a cycle)",
                    used.attribute("USE").unwrap_or_default()
                )));
            }
            self.scene.report.warn(format!("{}: USE inside its own DEF (a cycle); left out", used.label()));
            return Ok(());
        }
        // X3D 4: grouping nodes and Shape have `visible`.
        let visible = n.field_or("visible", true)?;
        if n.attribute("DEF").is_some_and(|d| self.visible_targets.contains(d)) {
            // A ROUTE can change `visible`: keep the subtree behind a
            // pseudo-switch (0 = shown, −1 = hidden), the way an animated
            // Switch keeps every child.
            let id = self.scene.switches.len() as u32;
            self.scene.switches.push(if visible { 0 } else { -1 });
            self.visibility.entry(n.id()).or_default().push(id);
            self.switch_guards.push(SwitchGuard { switch: id, child: 0 });
            let result = self.visit_node(n, world, depth);
            self.switch_guards.pop();
            return result;
        }
        if !visible {
            return Ok(());
        }
        self.visit_node(n, world, depth)
    }

    fn visit_node(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        let name = n.name();
        match name {
            "Transform" => {
                // Every Transform *instance* becomes a node in the transform
                // tree, so a ROUTE can move it (and everything under it) later.
                let trs = trs_of(n)?;
                let world = world * trs.matrix();
                let id = self.scene.nodes.len() as u32;
                self.scene.nodes.push(TransformNode { parent: Some(self.node()), local: Local::Trs(trs), world });
                self.used_as(n, id);
                self.node_stack.push(id);
                let result = self.children(n, world, depth);
                self.node_stack.pop();
                result
            }
            // A group whose bounds (or its proxy's) the viewer collides with; the proxy is never drawn.
            "Collision" => {
                let first = self.scene.draws.len();
                let result = self.children(n, world, depth);
                let proxy = elements(n).find(|c| c.attribute("containerField") == Some("proxy"));
                let bounds = match proxy {
                    Some(p) => {
                        let mark = self.scene.draws.len();
                        self.visit(p, world, depth + 1)?;
                        let b = self.scene.draws[mark..]
                            .iter()
                            .map(Draw::world_bounds)
                            .fold(crate::scene::Aabb::EMPTY, crate::scene::Aabb::union);
                        self.scene.draws.truncate(mark);
                        b
                    }
                    None => self.scene.draws[first..]
                        .iter()
                        .map(Draw::world_bounds)
                        .fold(crate::scene::Aabb::EMPTY, crate::scene::Aabb::union),
                };
                if !bounds.is_empty() {
                    let local = bounds.transformed(&world.inverse());
                    let enabled = n.field_or("enabled", n.field_or("collide", true)?)?;
                    self.collisions.insert(n.id(), (self.node(), local.center(), local.size(), enabled));
                }
                result
            }
            "Anchor" => {
                let anchor = self.anchor(n)?;
                self.anchors.push(self.scene.anchors.len() as u32);
                self.scene.anchors.push(anchor);
                let result = self.children(n, world, depth);
                self.anchors.pop();
                result
            }
            _ if GROUPS.contains(&name) => self.children(n, world, depth),
            "InstancedShapes" => self.instanced_shapes(n, world, depth),
            "LayerSet" => self.layer_set(n, world, depth),
            // Outside a LayerSet a layer is drawn as a group of layer 0.
            "Layer" | "LayoutLayer" if self.layer == 0 && !self.seen_layer_set => {
                self.scene.report.approximated(&format!("{name} outside a LayerSet (drawn in layer 0)"));
                self.layer_contents(n, world, depth)
            }
            "Layer" | "LayoutLayer" => self.layer_contents(n, world, depth),
            "LayoutGroup" => self.layout_group(n, world, depth),
            // X3D 4 Layout component: children in pixels, facing the screen (the same node ScreenFontStyle
            // text uses, one unit = one pixel), kept up to date by `Scene::set_viewport` / `set_viewer`.
            "ScreenGroup" => {
                let points = 1.0 / crate::layering::PIXELS_PER_POINT;
                let id = self.scene.nodes.len() as u32;
                let local = Local::Screen { points, layer: self.layer, matrix: Mat4::IDENTITY };
                self.scene.nodes.push(TransformNode { parent: Some(self.node()), local, world });
                self.node_stack.push(id);
                let result = self.children(n, world, depth);
                self.node_stack.pop();
                result
            }
            // Read by its Layer or LayoutGroup.
            "Viewport" | "Layout" => Ok(()),
            "PickableGroup" => {
                let types: Vec<String> = n.field_or("objectType", vec!["ALL".to_owned()])?;
                self.pickables.push((n.field_or("pickable", true)?, types));
                let first = self.scene.draws.len() as u32;
                let result = self.children(n, world, depth);
                let here = self.pickables.pop().unwrap_or((true, Vec::new()));
                // Inner groups finished first and keep their objectType. Pickability is counted per draw
                // (every unpickable group around it), so `set_pickable` can change it later.
                let end = self.scene.draws.len() as u32;
                for d in first..end {
                    let e = self.draw_pick.entry(d).or_insert_with(|| here.clone());
                    e.0 &= here.0;
                    if !here.0 {
                        self.scene.draws[d as usize].unpickable += 1;
                    }
                }
                self.pickable_ranges.entry(n.id()).or_default().push((first, end, here.0));
                result
            }
            "HAnimHumanoid" => self.hanim_humanoid(n, world, depth),
            "HAnimJoint" | "HAnimSite" => self.hanim_joint(n, world, depth),
            "HAnimSegment" => self.hanim_segment(n, world, depth),
            // Read by their joint, segment or humanoid.
            "HAnimDisplacer" | "HAnimMotion" | "HAnimPose" => Ok(()),
            // Its geometry is drawn by the Shapes that hold it; `tessellationScale` is a hint, not applied.
            "NurbsSet" => Ok(()),
            // Read when a FontStyle names its family (`library_font`).
            "FontLibrary" => Ok(()),
            // A node of the transform tree whose turn follows the viewer (`Scene::face_billboards`).
            "Billboard" => {
                let axis = n.field_or("axisOfRotation", Vec3::Y)?;
                let id = self.scene.nodes.len() as u32;
                let local = Local::Billboard { axis, rotation: Quat::IDENTITY };
                self.scene.nodes.push(TransformNode { parent: Some(self.node()), local, world });
                self.node_stack.push(id);
                let result = self.children(n, world, depth);
                self.node_stack.pop();
                result
            }
            "LOD" => {
                // Keep every level; the renderer picks one per frame from the
                // camera's distance to `center`.
                let group = self.scene.lod_groups;
                self.scene.lod_groups += 1;
                let center = world.transform_point3(n.field_or("center", Vec3::ZERO)?);
                // 19775-1 25.4.3: the viewer's distance is measured in the LOD's own coordinates,
                // scaling included; the renderer measures in the world, so the ranges are scaled
                // into it (by the mean of the axes' scales, which is exact for a uniform scale, as
                // a UNIT length or a model scaled to fit is).
                let s = world.to_scale_rotation_translation().0.abs();
                let to_world = (s.x * s.y * s.z).cbrt();
                let range: Vec<f32> = n.field_or::<Vec<f32>>("range", Vec::new())?;
                let range: Arc<[f32]> = range.into_iter().map(|r| r * to_world).collect();
                // Only nodes are levels: a ROUTE, IMPORT or `field` written inside the LOD is not.
                let levels = elements(n).filter(|c| is_node(c.tag_name().name())).count() as u32;
                let mut level = 0;
                for child in elements(n) {
                    if !is_node(child.tag_name().name()) {
                        self.visit(child, world, depth + 1)?;
                        continue;
                    }
                    let tag = LodTag { group, level, center, range: Arc::clone(&range), levels };
                    level += 1;
                    self.lod.push(tag);
                    let result = self.visit(child, world, depth + 1);
                    self.lod.pop();
                    result?;
                }
                Ok(())
            }
            "Switch" => {
                // whichChoice = -1 shows nothing. (X3D 4 calls the field `children`, X3D 3 `choice`;
                // in XML both are just child elements.)
                let choice: i32 = n.field_or("whichChoice", -1)?;
                if n.attribute("DEF").is_some_and(|d| self.route_targets.contains(d)) {
                    // A ROUTE can change whichChoice: keep every child, each
                    // guarded by "this Switch is on child i".
                    let id = self.scene.switches.len() as u32;
                    self.scene.switches.push(choice);
                    self.used_as(n, id);
                    for (i, child) in elements(n).enumerate() {
                        self.switch_guards.push(SwitchGuard { switch: id, child: i as u32 });
                        let result = self.visit(child, world, depth + 1);
                        self.switch_guards.pop();
                        result?;
                    }
                    return Ok(());
                }
                match usize::try_from(choice).ok().and_then(|i| elements(n).nth(i)) {
                    Some(chosen) => self.visit(chosen, world, depth + 1),
                    None => Ok(()),
                }
            }
            "Shape" => match self.shape(n, world) {
                // 🦀 A match guard (`if …`) decides per error whether to recover.
                Err(e) if !self.opts.strict => {
                    self.scene.report.warn(format!("skipped a Shape: {e}"));
                    Ok(())
                }
                other => other,
            },
            // An X3DShapeNode: a sibling of Shape with its own Appearance, not a geometry inside one.
            "ParticleSystem" => self.particle_system(n),
            "GaussianSplats" => self.gaussian_splats(n),
            "VolumeData" | "SegmentedVolumeData" | "IsoSurfaceVolumeData" => self.volume(n),
            "DirectionalLight" | "PointLight" | "SpotLight" => self.light(n, world),
            "TextureProjector" | "TextureProjectorParallel" => self.projector(n),
            "EnvironmentLight" => self.environment_light(n),
            "Viewpoint" | "OrthoViewpoint" => self.viewpoint(n, world),
            "GeoViewpoint" => self.geo_viewpoint(n, world),
            "GeoLocation" => self.geo_location(n, world, depth),
            "GeoTransform" => self.geo_transform(n, world, depth),
            "GeoLOD" => self.geo_lod(n, world, depth),
            // Read by the nodes that name them (the scene's frame comes from the first GeoOrigin).
            "GeoOrigin" | "GeoMetadata" => Ok(()),
            // Viewpoints in a group: listed under its description (or hidden with it); the group's
            // `size` / `center` region, which would offer them only near it, is not kept.
            "ViewpointGroup" => {
                if n.field_or("size", Vec3::ZERO)? != Vec3::ZERO {
                    self.scene.report.approximated("ViewpointGroup size (its viewpoints are offered everywhere)");
                }
                let description = n.attribute("description").unwrap_or_default().to_owned();
                self.viewpoint_groups.push((description, n.field_or("displayed", true)?));
                let result = elements(n).try_for_each(|c| self.visit(c, world, depth + 1));
                self.viewpoint_groups.pop();
                result
            }
            "NavigationInfo" => {
                if !std::mem::replace(&mut self.seen_navigation, true) {
                    self.scene.headlight = n.field_or("headlight", true)?;
                    let avatar: Vec<f32> = n.field_or("avatarSize", Vec::new())?;
                    // Lengths (and a speed) in the file's length unit; the camera works in metres.
                    let l = self.length_unit;
                    if let Some(&r) = avatar.first() {
                        self.avatar_radius = r.max(0.0);
                    }
                    let nav = &mut self.scene.navigation;
                    for (slot, v) in nav.avatar.iter_mut().zip(&avatar) {
                        *slot = v.max(0.0) * l;
                    }
                    nav.speed = n.field_or("speed", 1.0f32)?.max(0.0) * l;
                    let types: Vec<String> = n.field_or("type", Vec::new())?;
                    if !types.is_empty() {
                        nav.types = types.iter().map(|t| t.to_ascii_uppercase()).collect();
                    }
                    if n.attribute("transitionType").is_some() {
                        nav.transition_type = n.field_or("transitionType", Vec::new())?;
                    }
                    nav.transition_time = n.field_or("transitionTime", 1.0f64)?.max(0.0);
                }
                Ok(())
            }
            "Background" | "TextureBackground" if self.layer != 0 => self.layer_background(n),
            "Fog" if self.layer != 0 => {
                let l = &mut self.scene.layers[self.layer as usize];
                let range: f32 = n.field_or("visibilityRange", 0.0)?;
                if l.fog.is_none() && range > 0.0 {
                    let kind = n.attribute("fogType").unwrap_or("LINEAR").trim().trim_matches('"').to_ascii_uppercase();
                    l.fog = Some(Fog {
                        color: n.field_or("color", Vec3::ONE)?,
                        exponential: kind.starts_with("EXPONENTIAL"),
                        visibility_range: range,
                    });
                }
                Ok(())
            }
            "Background" | "TextureBackground" => self.background(n),
            "Fog" => self.fog(n),
            // Read by its parent group (`children`), which hands it to its siblings.
            "ClipPlane" | "LocalFog" => Ok(()),
            "Inline" => self.inline(n, world),
            "EspduTransform" => self.espdu_transform(n, world, depth),
            "TransmitterPdu" | "SignalPdu" | "ReceiverPdu" => {
                self.radio_pdu(n, crate::dis::runtime::RadioKind::of(name).expect("matched"));
                Ok(())
            }
            "DISEntityManager" => self.entity_manager(n),
            // Read by its DISEntityManager.
            "DISEntityTypeMapping" => Ok(()),
            "RigidBodyCollection" => self.rigid_body_collection(n, world),
            "CollisionSensor" => self.collision_sensor(n),
            // A CollisionCollection or CollisionSpace counts where a collection's `collider` or a
            // CollisionSensor names it; a Contact is what a CollisionSensor sends, nothing to draw.
            "CollisionCollection" | "CollisionSpace" | "Contact" => Ok(()),
            // A collidable placed in the scene graph draws its shape where it sits (static).
            "CollidableShape" | "CollidableOffset" => self.collidable(n, world, depth, &mut Vec::new()),
            _ if crate::sound::SOUND_ROOTS.contains(&name) => {
                let root = self.audio_node(n, 0)?;
                let node = self.node();
                self.scene.sounds.push(crate::sound::SoundGraph { root, node });
                Ok(())
            }
            // TimeSensors, interpolators… are wired up from the ROUTEs at the end.
            _ if is_behaviour(name) || name == "EaseInEaseOut" || name.ends_with("Interpolator2D") => Ok(()),
            _ if is_silent(name) => Ok(()),
            other => {
                self.scene.report.unsupported(other);
                Ok(())
            }
        }
    }

    // --- Rigid body physics ------------------------------------------------

    fn rigid_body_collection(&mut self, n: Node<'a, 'i>, world: Mat4) -> Result<()> {
        use crate::physics::{Body, BodyCollection, Drive, Joint, JointKind, Motion, Sleep};
        let ci = self.scene.physics.len() as u32;
        let mut coll = BodyCollection {
            def: n.attribute("DEF").map(str::to_owned),
            enabled: n.field_or("enabled", true)?,
            gravity: n.field_or("gravity", Vec3::new(0.0, -9.8, 0.0))?,
            iterations: n.field_or("iterations", 10i32)?.clamp(1, 255) as u32,
            ..Default::default()
        };
        let speed = n.field_or("maxCorrectionSpeed", -1.0f32)?;
        coll.max_correction_speed =
            if n.field_or("errorCorrection", 0.8f32)? <= 0.0 { Some(0.0) } else { (speed >= 0.0).then_some(speed) };
        self.physics_ids.insert(n.id(), crate::physics::Part::Collection { collection: ci });
        let sleeps = n.field_or("autoDisable", false)?;
        let sleep_field = |c: Node<'a, 'i>, f: &str, d: f32| {
            c.field(f).map(|v: Option<f32>| v.map_or_else(|| n.field_or(f, d), Ok))?
        };
        let mut index_of: HashMap<NodeId, usize> = HashMap::new();
        let mut joints = Vec::new();
        for c in elements(n) {
            let c = self.resolve(c)?;
            match c.name() {
                "RigidBody" if !index_of.contains_key(&c.id()) => {
                    let position: Vec3 = c.field_or("position", Vec3::ZERO)?;
                    let orientation: Quat = c.field_or("orientation", Quat::IDENTITY)?;
                    let node = self.scene.nodes.len() as u32;
                    let trs = Trs { translation: position, rotation: orientation, ..Trs::default() };
                    let body_world = world * trs.matrix();
                    self.scene.nodes.push(TransformNode {
                        parent: Some(self.node()),
                        local: Local::Trs(trs),
                        world: body_world,
                    });
                    self.node_stack.push(node);
                    let mut colliders = Vec::new();
                    let mut density_model = None;
                    let mut result = Ok(());
                    for g in elements(c) {
                        if g.attribute("containerField") == Some("massDensityModel") {
                            density_model = solid(self.resolve(g)?)?;
                            continue;
                        }
                        if let Err(e) = self.resolve(g).and_then(|g| self.collidable(g, body_world, 0, &mut colliders))
                        {
                            result = Err(e);
                            break;
                        }
                    }
                    self.node_stack.pop();
                    result?;
                    let bi = coll.bodies.len();
                    index_of.insert(c.id(), bi);
                    self.physics_ids.insert(c.id(), crate::physics::Part::Body { collection: ci, body: bi as u32 });
                    let linear_velocity = c.field_or("linearVelocity", Vec3::ZERO)?;
                    let angular_velocity = c.field_or("angularVelocity", Vec3::ZERO)?;
                    let inertia: Vec<f32> = c.field_or("inertia", Vec::new())?;
                    // SFMatrix3f is written row by row; an inertia is symmetric, so the order does not matter.
                    let inertia = <[f32; 9]>::try_from(inertia).ok().map(|m| glam::Mat3::from_cols_array(&m));
                    coll.bodies.push(Body {
                        def: c.attribute("DEF").map(str::to_owned),
                        node,
                        enabled: c.field_or("enabled", true)?,
                        fixed: c.field_or("fixed", false)?,
                        mass: c.field_or("mass", 1.0f32)?.max(1e-4),
                        center_of_mass: c.field_or("centerOfMass", Vec3::ZERO)?,
                        position,
                        orientation,
                        linear_velocity,
                        angular_velocity,
                        auto_damp: c.field_or("autoDamp", false)?,
                        linear_damping: c.field_or("linearDampingFactor", 0.001f32)?,
                        angular_damping: c.field_or("angularDampingFactor", 0.001f32)?,
                        colliders,
                        anim: None,
                        forces: c.field_or("forces", Vec::new())?,
                        torques: c.field_or("torques", Vec::new())?,
                        inertia: inertia.filter(|i| *i != glam::Mat3::IDENTITY),
                        density_model,
                        use_gravity: c.field_or("useGlobalGravity", true)?,
                        auto_disable: if sleeps && c.field_or("autoDisable", true)? {
                            Some(Sleep {
                                linear_speed: sleep_field(c, "disableLinearSpeed", 0.0)?,
                                angular_speed: sleep_field(c, "disableAngularSpeed", 0.0)?,
                                time: sleep_field(c, "disableTime", 0.0)?,
                            })
                        } else {
                            None
                        },
                        now: Motion { position, orientation, linear_velocity, angular_velocity },
                    });
                }
                "RigidBody" => {}
                "BallJoint"
                | "SingleAxisHingeJoint"
                | "SliderJoint"
                | "UniversalJoint"
                | "DoubleAxisHingeJoint"
                | "MotorJoint" => {
                    joints.push(c);
                }
                // The `collider`: which collidables touch, and how (without one, all of them do).
                "CollisionCollection" if coll.collider.is_none() => {
                    coll.collider = Some(self.collision_filter(c)?);
                    self.collision_collections.insert(c.id(), ci);
                }
                "CollisionCollection" => {
                    self.scene.report.approximated(
                        "a second CollisionCollection in a RigidBodyCollection (the first is its collider)",
                    );
                }
                "CollisionSensor" => self.collision_sensor(c)?,
                other => self.scene.report.unsupported(&format!("{other} (in a RigidBodyCollection)")),
            }
        }
        for j in joints {
            let mut ends = [None, None];
            for b in elements(j) {
                let slot = usize::from(b.attribute("containerField") == Some("body2"));
                let b = self.resolve(b)?;
                ends[slot] = index_of.get(&b.id()).copied();
            }
            let axis = |f: &str, d: Vec3| j.field_or(f, d).map(|a: Vec3| a.normalize_or(d));
            let kind = match j.name() {
                "BallJoint" => JointKind::Ball,
                "SingleAxisHingeJoint" => JointKind::Hinge {
                    axis: axis("axis", Vec3::Y)?,
                    min: j.field_or("minAngle", -std::f32::consts::PI)?,
                    max: j.field_or("maxAngle", std::f32::consts::PI)?,
                },
                "SliderJoint" => JointKind::Slider {
                    axis: axis("axis", Vec3::Y)?,
                    min: j.field_or("minSeparation", 0.0f32)?,
                    max: j.field_or("maxSeparation", 1.0f32)?,
                    force: j.field_or("sliderForce", 0.0f32)?,
                },
                "MotorJoint" => {
                    let enabled = j.field_or("enabledAxes", 1i32)?.clamp(0, 3) as usize;
                    let mut axes = [None; 3];
                    for (k, slot) in axes.iter_mut().enumerate().take(enabled) {
                        let a: Vec3 = j.field_or(&format!("motor{}Axis", k + 1), Vec3::ZERO)?;
                        if a.length_squared() > 1e-12 {
                            *slot = Some(crate::physics::MotorAxis {
                                axis: a.normalize(),
                                angle: j.field_or(&format!("axis{}Angle", k + 1), 0.0f32)?,
                                torque: j.field_or(&format!("axis{}Torque", k + 1), 0.0f32)?,
                            });
                        }
                    }
                    JointKind::Motor { axes, auto_calc: j.field_or("autoCalc", false)? }
                }
                name => {
                    let double = name == "DoubleAxisHingeJoint";
                    let mut drives = [Drive::default(); 2];
                    if double {
                        for (k, d) in drives.iter_mut().enumerate() {
                            d.speed = j.field_or(&format!("desiredAngularVelocity{}", k + 1), 0.0f32)?;
                            d.max_torque = j.field_or(&format!("maxTorque{}", k + 1), 0.0f32)?.max(0.0);
                        }
                        if ["suspensionForce", "suspensionErrorCorrection"].iter().any(|f| j.attribute(*f).is_some()) {
                            self.scene.report.approximated("DoubleAxisHingeJoint (its suspension is rigid)");
                        }
                    }
                    let limit = |f: &str, d: f32| if double { j.field_or(f, d) } else { Ok(d) };
                    JointKind::TwoAxis {
                        axis1: axis("axis1", Vec3::X)?,
                        axis2: axis("axis2", Vec3::Y)?,
                        min1: limit("minAngle1", -std::f32::consts::PI)?,
                        max1: limit("maxAngle1", std::f32::consts::PI)?,
                        drives: double.then_some(drives),
                    }
                }
            };
            let stop = if j.name() == "DoubleAxisHingeJoint" { "stop1" } else { "stop" };
            let part = crate::physics::Part::Joint { collection: ci, joint: coll.joints.len() as u32 };
            self.physics_ids.insert(j.id(), part);
            coll.joints.push(Joint {
                def: j.attribute("DEF").map(str::to_owned),
                stop_bounce: j.field_or(&format!("{stop}Bounce"), 0.0f32)?.clamp(0.0, 1.0),
                stop_corrects: j.field_or(&format!("{stop}ErrorCorrection"), 0.8f32)? > 0.0,
                readings: Vec::new(),
                outputs: j.field_or("forceOutput", vec!["NONE".to_owned()])?,
                anim: None,
                kind,
                body1: ends[0],
                body2: ends[1],
                anchor: j.field_or("anchorPoint", Vec3::ZERO)?,
            });
        }
        self.scene.physics.push(coll);
        Ok(())
    }

    /// A CollidableShape or CollidableOffset: its own transform node, its shape drawn under it,
    /// and its collision shape pushed onto `out` (placed in the frame of the node we are inside).
    fn collidable(
        &mut self,
        n: Node<'a, 'i>,
        world: Mat4,
        depth: usize,
        out: &mut Vec<crate::physics::Collider>,
    ) -> Result<()> {
        use crate::physics::{Collider, ColliderShape};
        if depth > 32 || !n.field_or("enabled", true)? {
            return Ok(());
        }
        let trs = Trs {
            translation: n.field_or("translation", Vec3::ZERO)?,
            rotation: n.field_or("rotation", Quat::IDENTITY)?,
            ..Trs::default()
        };
        let world = world * trs.matrix();
        let node = self.scene.nodes.len() as u32;
        self.scene.nodes.push(TransformNode { parent: Some(self.node()), local: Local::Trs(trs), world });
        self.node_stack.push(node);
        let id = self.collidable_id(n);
        let mut inner = Vec::new();
        let result = (|| -> Result<()> {
            for c in elements(n) {
                let c = self.resolve(c)?;
                match c.name() {
                    "Shape" => {
                        let first = self.scene.draws.len();
                        self.shape(c, world)?;
                        let geometry =
                            elements(c).find(|g| !g.has_tag_name("Appearance")).map(|g| self.resolve(g)).transpose()?;
                        let shape = match geometry.map(|g| (g.tag_name().name(), g)) {
                            Some(("Box", g)) => ColliderShape::Box { size: g.field_or("size", Vec3::splat(2.0))? },
                            Some(("Sphere", g)) => ColliderShape::Sphere { radius: g.field_or("radius", 1.0)? },
                            Some(("Cylinder", g)) => ColliderShape::Cylinder {
                                radius: g.field_or("radius", 1.0)?,
                                height: g.field_or("height", 2.0)?,
                            },
                            Some(("Cone", g)) => ColliderShape::Cone {
                                radius: g.field_or("bottomRadius", 1.0)?,
                                height: g.field_or("height", 2.0)?,
                            },
                            other => {
                                // Any other geometry collides as the box around its vertices.
                                let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
                                for d in &self.scene.draws[first..] {
                                    for v in &d.mesh.vertices {
                                        lo = lo.min(Vec3::from(v.position));
                                        hi = hi.max(Vec3::from(v.position));
                                    }
                                }
                                if lo.x > hi.x {
                                    continue;
                                }
                                if let Some((name, _)) = other {
                                    self.scene
                                        .report
                                        .approximated(&format!("{name} collidable (collides as its bounding box)"));
                                }
                                inner.push(Collider {
                                    shape: ColliderShape::Box { size: hi - lo },
                                    translation: (lo + hi) * 0.5,
                                    rotation: Quat::IDENTITY,
                                    collidable: [id, id],
                                });
                                continue;
                            }
                        };
                        inner.push(Collider {
                            shape,
                            translation: Vec3::ZERO,
                            rotation: Quat::IDENTITY,
                            collidable: [id, id],
                        });
                    }
                    "CollidableShape" | "CollidableOffset" => self.collidable(c, world, depth + 1, &mut inner)?,
                    other => self.scene.report.unsupported(&format!("{other} (in a {})", n.name())),
                }
            }
            Ok(())
        })();
        self.node_stack.pop();
        result?;
        out.extend(inner.into_iter().map(|c| Collider {
            shape: c.shape,
            translation: trs.translation + trs.rotation * c.translation,
            rotation: trs.rotation * c.rotation,
            // The outermost collidable around it ends up second.
            collidable: [c.collidable[0], id],
        }));
        Ok(())
    }

    /// A collidable node's id (DEF/USE share one).
    fn collidable_id(&mut self, n: Node<'a, 'i>) -> u32 {
        let next = self.collidable_ids.len() as u32;
        *self.collidable_ids.entry(n.id()).or_insert(next)
    }

    /// A CollisionCollection: its collidables (through CollisionSpaces too) and contact parameters.
    fn collision_filter(&mut self, n: Node<'a, 'i>) -> Result<crate::physics::CollisionFilter> {
        fn gather<'a, 'i>(l: &mut Loader<'a, 'i>, n: Node<'a, 'i>, depth: usize, out: &mut Vec<u32>) -> Result<()> {
            for c in elements(n) {
                let c = l.resolve(c)?;
                match c.name() {
                    "CollidableShape" | "CollidableOffset" => {
                        let id = l.collidable_id(c);
                        if !out.contains(&id) {
                            out.push(id);
                        }
                    }
                    "CollisionSpace" if depth < 16 && c.field_or("enabled", true)? => gather(l, c, depth + 1, out)?,
                    _ => {}
                }
            }
            Ok(())
        }
        let mut members = Vec::new();
        gather(self, n, 0, &mut members)?;
        let applied: Vec<String> = n.field_or("appliedParameters", vec!["BOUNCE".to_owned()])?;
        let has = |p: &str| applied.iter().any(|a| a == p);
        let friction: Vec2 = n.field_or("frictionCoefficients", Vec2::ZERO)?;
        if applied
            .iter()
            .any(|a| !matches!(a.as_str(), "BOUNCE" | "USER_FRICTION" | "FRICTION_COEFFICIENT-2" | "DEFAULT"))
        {
            self.scene.report.approximated(
                "CollisionCollection appliedParameters past BOUNCE and USER_FRICTION (slip, softness and surface speed are not read)",
            );
        }
        Ok(crate::physics::CollisionFilter {
            enabled: n.field_or("enabled", true)?,
            members,
            bounce: if has("BOUNCE") { n.field_or("bounce", 0.0f32)?.clamp(0.0, 1.0) } else { 0.0 },
            min_bounce_speed: n.field_or("minBounceSpeed", 0.1f32)?.max(0.0),
            friction: (has("USER_FRICTION") || has("FRICTION_COEFFICIENT-2")).then(|| friction.x.max(0.0)),
        })
    }

    /// A CollisionSensor: an event source for the contacts of the CollisionCollection it holds.
    fn collision_sensor(&mut self, n: Node<'a, 'i>) -> Result<()> {
        if self.sensor_ids.contains_key(&n.id()) {
            return Ok(());
        }
        let mut collider = None;
        for c in elements(n) {
            let c = self.resolve(c)?;
            if c.has_tag_name("CollisionCollection") {
                collider = Some(c.id());
                break;
            }
        }
        let index = self.scene.collision_sensors.len();
        self.sensor_ids.insert(n.id(), index as u32);
        self.sensor_colliders.push((index, collider));
        self.scene.collision_sensors.push(crate::physics::CollisionSensor {
            def: n.attribute("DEF").map(str::to_owned),
            enabled: n.field_or("enabled", true)?,
            collection: None,
            active: false,
            anim: None,
        });
        Ok(())
    }

    // --- Sound -------------------------------------------------------------

    /// A Sound-component node and its inputs (USE resolved), as data for a host to play.
    fn audio_node(&mut self, n: Node<'a, 'i>, depth: usize) -> Result<crate::sound::AudioNode> {
        let n = self.resolve(n)?;
        let fields = n
            .attributes()
            .filter(|a| !matches!(a.name(), "DEF" | "USE" | "containerField" | "class" | "id" | "style"))
            .map(|a| (a.name().to_owned(), a.value().to_owned()))
            .collect();
        let mut inputs = Vec::new();
        if depth < 64 {
            for c in elements(n) {
                let c = self.resolve(c)?;
                if crate::sound::is_sound_node(c.name()) {
                    inputs.push(self.audio_node(c, depth + 1)?);
                } else {
                    self.scene.report.unsupported(&format!("{} (as a sound input)", c.name()));
                }
            }
        }
        Ok(crate::sound::AudioNode {
            kind: n.name().to_owned(),
            def: n.attribute("DEF").map(str::to_owned),
            fields,
            inputs,
        })
    }

    // --- Shape -------------------------------------------------------------

    fn shape(&mut self, n: Node<'a, 'i>, world: Mat4) -> Result<()> {
        let mut appearance = None;
        let mut geometry = None;
        for c in elements(n) {
            if self.skip_missing_use(c) {
                continue; // a missing Appearance draws the default look; a missing geometry, nothing
            }
            let c = self.resolve(c)?;
            if c.has_tag_name("Appearance") {
                appearance = Some(c);
            } else if geometry.is_none() {
                geometry = Some(c);
            }
        }
        // A Shape with no geometry is legal and draws nothing.
        let Some(g) = geometry else { return Ok(()) };
        let Some(mesh) = self.mesh_for(g)? else {
            return Ok(());
        };
        let material_id = self.material_id(appearance, &mesh)?;
        // A 3D texture with no texture coordinates of the geometry's own fills its bounding box (s along x,
        // t along y, r along z). 2D defaults (a Box's faces, a Sphere's wrap) would only show the r = 0 slice.
        let mesh = if self.scene.materials[material_id as usize].textures.volume.is_some()
            && self.child(g, TEXCOORD_NODES)?.is_none()
        {
            Arc::new(geometry::box_texcoords(&mesh))
        } else {
            mesh
        };
        let label = self.label(n, "Shape");
        // Text in a ScreenFontStyle: under a node that sizes it in pixels and turns it to the screen.
        let screen = match g.has_tag_name("Text").then(|| self.child(g, &["ScreenFontStyle"])).transpose()?.flatten() {
            Some(fs) => {
                let points = fs.field_or("pointSize", 12.0f32)?;
                let id = self.scene.nodes.len() as u32;
                let local = Local::Screen { points, layer: self.layer, matrix: Mat4::IDENTITY };
                self.scene.nodes.push(TransformNode { parent: Some(self.node()), local, world });
                self.node_stack.push(id);
                true
            }
            None => false,
        };
        self.scene.draws.push(Draw {
            label,
            lod: self.lod.as_slice().into(),
            scopes: self.scopes.as_slice().into(),
            clips: self.clips.as_slice().into(),
            anchor: self.anchors.last().copied(),
            layer: self.layer,
            node: self.node(),
            material: self.scene.materials[material_id as usize].clone(),
            material_id,
            switches: self.switch_guards.as_slice().into(),
            sensors: self.nearest_sensors().into(),
            fog: self.local_fogs.last().copied(),
            cast_shadow: n.field_or("castShadow", true)?,
            unpickable: 0,
            mesh,
            transform: world,
        });
        // AcousticProperties: the surface reflects, lets through and absorbs sound (sound::paths), and joins the
        // room a sound host reverberates (sound::Room).
        if let Some(ap) = appearance.map(|a| self.child(a, &["AcousticProperties"])).transpose()?.flatten() {
            self.scene.acoustics.push(crate::sound::AcousticSurface {
                draw: self.scene.draws.len() as u32 - 1,
                absorption: ap.field_or("absorption", 0.0f32)?,
                diffuse: ap.field_or("diffuse", 0.0f32)?,
                refraction: ap.field_or("refraction", 0.0f32)?,
                specular: ap.field_or("specular", 0.0f32)?,
            });
        }
        if screen {
            self.node_stack.pop();
        }
        Ok(())
    }

    /// The perception label of a drawn node (S7): its nearest DEF and its innermost PROTO instance,
    /// which expansion marks with `x3d-instance`, `x3d-proto` and `x3d-appinfo` (proto.rs).
    fn label(&mut self, n: Node<'a, 'i>, kind: &str) -> u32 {
        let def = n.ancestors().find_map(|a| a.attribute("DEF")).unwrap_or_default().to_owned();
        let instance = n.ancestors().find(|a| a.attribute("x3d-instance").is_some()).map(|a| {
            let traits = a
                .attribute("x3d-appinfo")
                .unwrap_or_default()
                .split_whitespace()
                .filter(|t| t.contains(':') && t.contains('/'))
                .map(str::to_owned)
                .collect();
            (
                a.attribute("x3d-instance").unwrap_or_default().to_owned(),
                a.attribute("x3d-proto").unwrap_or_default().to_owned(),
                traits,
            )
        });
        let l = crate::scene::Label { def, kind: kind.to_owned(), instance };
        if let Some(&i) = self.label_ids.get(&l) {
            return i;
        }
        let i = self.scene.labels.len() as u32;
        self.scene.labels.push(l.clone());
        self.label_ids.insert(l, i);
        i
    }

    fn mesh_for(&mut self, g: Node<'a, 'i>) -> Result<Option<Arc<Mesh>>> {
        if let Some(cached) = self.meshes.get(&g.id()) {
            return Ok(cached.clone()); // cloning an Arc = bumping a counter
        }
        let built = self.build_geometry(g)?.map(Arc::new);
        self.meshes.insert(g.id(), built.clone());
        Ok(built)
    }

    fn build_geometry(&mut self, g: Node<'a, 'i>) -> Result<Option<Mesh>> {
        let segments = self.opts.segments;
        let parts = |side: bool, top: bool, bottom: bool| Parts { side, top, bottom };
        let mut mesh = match g.name() {
            "Box" => geometry::cuboid(self.size_of(g, "size", Vec3::splat(2.0))?),
            "Sphere" => geometry::sphere(self.length_of(g, "radius", 1.0)?, segments),
            "Cylinder" => geometry::cylinder(
                self.length_of(g, "radius", 1.0)?,
                self.length_of(g, "height", 2.0)?,
                parts(g.field_or("side", true)?, g.field_or("top", true)?, g.field_or("bottom", true)?),
                segments,
            ),
            "Cone" => geometry::cone(
                self.length_of(g, "bottomRadius", 1.0)?,
                self.length_of(g, "height", 2.0)?,
                parts(g.field_or("side", true)?, false, g.field_or("bottom", true)?),
                segments,
            ),
            "IndexedFaceSet" => {
                let polys = self.indexed_face_set(g)?;
                self.polygon_mesh(g, &polys)?
            }
            "TriangleSet"
            | "IndexedTriangleSet"
            | "TriangleFanSet"
            | "IndexedTriangleFanSet"
            | "TriangleStripSet"
            | "IndexedTriangleStripSet"
            | "QuadSet"
            | "IndexedQuadSet" => {
                let polys = self.triangle_family(g)?;
                self.polygon_mesh(g, &polys)?
            }
            "ElevationGrid" => {
                let polys = self.elevation_grid(g)?;
                self.polygon_mesh(g, &polys)?
            }
            "GeoElevationGrid" => self.geo_elevation_grid(g)?.tessellate(),
            "Extrusion" => self.extrusion(g)?.tessellate(),
            "IndexedLineSet" | "LineSet" => self.lines(g)?,
            "Arc2D" => geometry2d::arc(
                g.field_or("radius", 1.0)?,
                g.field_or("startAngle", 0.0)?,
                g.field_or("endAngle", std::f32::consts::FRAC_PI_2)?,
                segments,
            ),
            "ArcClose2D" => geometry2d::arc_close(
                g.field_or("radius", 1.0)?,
                g.field_or("startAngle", 0.0)?,
                g.field_or("endAngle", std::f32::consts::FRAC_PI_2)?,
                g.attribute("closureType").is_none_or(|c| c.trim().trim_matches('"') != "CHORD"),
                segments,
            ),
            "Circle2D" => geometry2d::circle(g.field_or("radius", 1.0)?, segments),
            "Disk2D" => geometry2d::disk(g.field_or("innerRadius", 0.0)?, g.field_or("outerRadius", 1.0)?, segments),
            "Rectangle2D" => geometry2d::rectangle(g.field_or("size", Vec2::splat(2.0))?),
            "TriangleSet2D" => geometry2d::triangle_set(&g.field_or::<Vec<Vec2>>("vertices", Vec::new())?),
            "Polyline2D" => geometry2d::polyline(&g.field_or::<Vec<Vec2>>("lineSegments", Vec::new())?),
            "Polypoint2D" => geometry2d::polypoint(&g.field_or::<Vec<Vec2>>("point", Vec::new())?),
            "Text" => self.text_layout(g)?.mesh(false),
            "NurbsCurve" | "NurbsPatchSurface" | "NurbsTrimmedSurface" | "NurbsSweptSurface" | "NurbsSwungSurface" => {
                match self.nurbs_geometry(g)? {
                    Some(mesh) => mesh,
                    None => return Ok(None),
                }
            }
            "PointSet" => {
                let points = self.points(g)?;
                let colors = self.colors(g)?;
                geometry::point_set(&points, colors.as_deref())
            }
            "InlineGeometry" => match self.inline_geometry(g)? {
                Some(mesh) => mesh,
                None => return Ok(None),
            },
            other => {
                self.scene.report.unsupported(other);
                return Ok(None);
            }
        };
        if mesh.topology == Topology::Triangles {
            // Geometry2D's filled shapes and Text are two-sided unless told otherwise.
            // So is InlineGeometry (X3D 4.1: its `solid` defaults to FALSE).
            let two_d = g.name().ends_with("2D") || matches!(g.name(), "Text" | "InlineGeometry");
            mesh.solid = g.field_or("solid", !two_d)?;
        }
        mesh.rgba_colors = self.child(g, &["ColorRGBA"])?.is_some();
        if self.child(g, &["Tangent"])?.is_some() && !mesh.has_tangents {
            // Tangents follow the coordinates of polygon geometry (IndexedFaceSet, the triangle sets,
            // ElevationGrid); on others the normal map's frame comes from screen-space derivatives.
            self.scene.report.ignored(&format!("Tangent on {} (only polygon geometry carries tangents)", g.name()));
        }
        mesh.label = g.label();
        self.fog_coordinates(g, &mut mesh)?;
        self.texgen(g, &mut mesh)?;
        Ok(Some(mesh))
    }

    /// Polygons → a mesh. With `attrib` children (FloatVertexAttribute, Matrix3VertexAttribute,
    /// Matrix4VertexAttribute) the mesh keeps one vertex per face corner, so each vertex knows its coordinate and
    /// takes that coordinate's attribute values (indexed like the points, as X3D says).
    fn polygon_mesh(&mut self, g: Node<'a, 'i>, polys: &Polygons) -> Result<Mesh> {
        let mut attribs = Vec::new();
        for c in elements(g) {
            let c = self.resolve(c)?;
            let (per_point, default) = match c.name() {
                "FloatVertexAttribute" => (0, 4),
                "Matrix3VertexAttribute" => (9, 9),
                "Matrix4VertexAttribute" => (16, 16),
                _ => continue,
            };
            let components = if per_point == 0 {
                let n: i32 = c.field_or("numComponents", default)?;
                if !(1..=4).contains(&n) {
                    self.scene.report.warn(format!("{}: numComponents {n} is not 1 to 4; clamped", c.label()));
                }
                n.clamp(1, 4) as u32
            } else {
                per_point
            };
            let name = c.attribute("name").unwrap_or_default().trim().to_owned();
            if name.is_empty() {
                self.scene.report.warn(format!("{}: no name, so no shader can read it", c.label()));
                continue;
            }
            let values: Vec<f32> = c.field_or("value", Vec::new())?;
            attribs.push((name, components, values));
        }
        let sets = std::mem::take(&mut self.pending_sets);
        let tangents = self.tangents(g, polys.points.len())?;
        if attribs.is_empty() && sets.is_empty() && tangents.is_none() {
            return Ok(polys.tessellate());
        }
        let mut mesh = polys.tessellate_unwelded();
        let corners: Vec<u32> = polys.faces.iter().filter(|f| f.len() >= 3).flatten().copied().collect();
        debug_assert_eq!(corners.len(), mesh.vertices.len());
        if !sets.is_empty() || tangents.is_some() {
            mesh.extra = vec![crate::scene::ExtraVertex::default(); mesh.vertices.len()];
            if let Some(t) = &tangents {
                for (e, &c) in mesh.extra.iter_mut().zip(&corners) {
                    e.tangent = t.get(c as usize).copied().unwrap_or_default();
                }
                mesh.has_tangents = true;
            }
            // (face, corner) of each unwelded vertex, in the same order as `corners`.
            let at: Vec<(usize, usize)> = polys
                .faces
                .iter()
                .enumerate()
                .filter(|(_, f)| f.len() >= 3)
                .flat_map(|(fi, f)| (0..f.len()).map(move |k| (fi, k)))
                .collect();
            for (s, (binding, mode)) in sets.iter().enumerate() {
                for (e, &(fi, k)) in mesh.extra.iter_mut().zip(&at) {
                    let v = match binding {
                        geometry::Binding::PerCorner(v) => v[fi][k],
                        geometry::Binding::PerFace(v) => v[fi],
                        geometry::Binding::None => Vec3::ZERO,
                    };
                    e.sets[s] = v.to_array();
                }
                mesh.set_texgen[s] = *mode;
            }
            mesh.texcoord_sets = 1 + sets.len() as u8;
        }
        for (name, components, values) in attribs {
            let k = components as usize;
            let points = values.len() / k;
            if points < polys.points.len() {
                self.scene.report.warn(format!(
                    "{}: attribute `{name}` has {points} values for {} coordinates; the missing ones are 0",
                    g.label(),
                    polys.points.len()
                ));
            }
            let mut out = Vec::with_capacity(corners.len() * k);
            for &c in &corners {
                let at = c as usize * k;
                match values.get(at..at + k) {
                    Some(v) => out.extend_from_slice(v),
                    None => out.extend(std::iter::repeat_n(0.0, k)),
                }
            }
            mesh.attributes.push(crate::scene::VertexAttribute { name, components, values: out });
        }
        Ok(mesh)
    }

    /// InlineGeometry (X3D 4.1): a mesh file (STL, PLY, OBJ or GLB; [`crate::meshfile`]) as this shape's geometry.
    /// `load='false'` draws nothing; `smooth` picks smooth or faceted normals where the file has none;
    /// `autoRefresh` is not run (a still).
    fn inline_geometry(&mut self, g: Node<'a, 'i>) -> Result<Option<Mesh>> {
        use crate::meshfile::{Format, read};
        if !g.field_or("load", true)? {
            return Ok(None);
        }
        let urls: Vec<String> = g.field_or("url", Vec::new())?;
        let mut tried = Vec::new();
        for url in &urls {
            let shown = if url.starts_with("data:") { "a data: url" } else { url.as_str() };
            // `file.glb#part=N`: only the triangles of material N (how an Inlined GLB names its Shapes).
            #[cfg(feature = "gltf")]
            let (url, part) = match url.rsplit_once("#part=") {
                Some((u, "none")) => (u, Some(None)),
                Some((u, n)) => n.parse().map_or((url.as_str(), None), |n| (u, Some(Some(n)))),
                None => (url.as_str(), None),
            };
            let bytes = if let Some(b) = data_url_bytes(url) {
                b
            } else if url.contains("://") {
                tried.push(format!("{shown} (not fetched)"));
                continue;
            } else if let Some(b) = self.dir.and_then(|dir| std::fs::read(dir.join(url)).ok()) {
                b
            } else if let Some(b) = crate::spz::provided(url) {
                (*b).clone() // handed over by the host (the browser build), as for GaussianSplats
            } else {
                tried.push(format!(
                    "{shown} ({})",
                    if self.dir.is_some() { "no file" } else { "no folder, not provided" }
                ));
                continue;
            };
            let Some(format) = Format::sniff(&bytes, url) else {
                tried.push(format!("{shown} (not STL, PLY, OBJ or GLB)"));
                continue;
            };
            #[cfg(feature = "gltf")]
            let polys = match part {
                Some(_) if format == Format::Glb => crate::gltfmesh::read_part(&bytes, part),
                _ => read(&bytes, format),
            };
            #[cfg(not(feature = "gltf"))]
            let polys = read(&bytes, format);
            match polys {
                Ok(mut polys) => {
                    if !g.field_or("smooth", true)? {
                        polys.crease_angle = 0.0;
                    }
                    let mut mesh = polys.tessellate();
                    mesh.has_colors = !matches!(polys.colors, geometry::Binding::None);
                    return Ok(Some(mesh));
                }
                Err(e) => tried.push(format!("{shown} ({e})")),
            }
        }
        self.scene.report.warn(format!("{}: no mesh read from {tried:?}", g.label()));
        Ok(None)
    }

    // --- Picking (picking.rs) ---------------------------------------------------

    /// A pick sensor's `pickingGeometry`, in its own space. `None` (with a warning) for a kind it can't use.
    fn pick_shape(&mut self, n: Node<'a, 'i>) -> Option<crate::picking::PickShape> {
        use crate::picking::PickShape;
        let g = elements(n)
            .filter(|c| c.attribute("containerField") != Some("pickTarget"))
            .find(|c| {
                c.attribute("containerField") == Some("pickingGeometry") || c.attribute("containerField").is_none()
            })
            .and_then(|c| self.resolve(c).ok());
        let Some(g) = g else {
            self.scene.report.warn(format!("{}: no pickingGeometry; it picks nothing", n.label()));
            return Some(PickShape::Points(Vec::new()));
        };
        let shape = match (n.name(), g.name()) {
            ("LinePickSensor", "IndexedLineSet" | "LineSet") => {
                let mesh = self.lines(g).ok()?;
                let p = |i: u32| Vec3::from(mesh.vertices[i as usize].position);
                PickShape::Segments(mesh.indices.chunks_exact(2).map(|s| (p(s[0]), p(s[1]))).collect())
            }
            ("PointPickSensor", "PointSet") => PickShape::Points(self.points(g).ok()?),
            ("PrimitivePickSensor" | "VolumePickSensor", "Box") => {
                PickShape::Box(g.field_or("size", Vec3::splat(2.0)).ok()? * 0.5)
            }
            ("PrimitivePickSensor" | "VolumePickSensor", "Sphere") => {
                PickShape::Sphere(g.field_or("radius", 1.0).ok()?)
            }
            ("PrimitivePickSensor" | "VolumePickSensor", "Cylinder") => {
                PickShape::Cylinder { radius: g.field_or("radius", 1.0).ok()?, height: g.field_or("height", 2.0).ok()? }
            }
            ("PrimitivePickSensor" | "VolumePickSensor", "Cone") => PickShape::Cone {
                radius: g.field_or("bottomRadius", 1.0).ok()?,
                height: g.field_or("height", 2.0).ok()?,
            },
            // Any other closed geometry: its triangles, in the sensor's space.
            ("VolumePickSensor", _) => match self.build_geometry(g).ok().flatten() {
                Some(mesh) if mesh.topology == Topology::Triangles && !mesh.indices.is_empty() => {
                    let p = |i: u32| Vec3::from(mesh.vertices[i as usize].position);
                    let triangles: Vec<[Vec3; 3]> =
                        mesh.indices.chunks_exact(3).map(|t| [p(t[0]), p(t[1]), p(t[2])]).collect();
                    PickShape::Volume { triangles, bounds: mesh.bounds }
                }
                _ => {
                    self.scene.report.warn(format!(
                        "{}: its {} encloses no volume; it picks nothing",
                        n.label(),
                        g.name()
                    ));
                    PickShape::Points(Vec::new())
                }
            },
            (sensor, other) => {
                self.scene.report.warn(format!("{}: a {sensor} cannot pick with a {other}", n.label()));
                PickShape::Points(Vec::new())
            }
        };
        Some(shape)
    }

    // --- HAnim (hanim.rs) -----------------------------------------------------

    /// A transform node for an HAnim node with Transform's fields (humanoid, joint, site).
    fn hanim_node(&mut self, n: Node<'a, 'i>, world: Mat4) -> Result<(u32, Mat4)> {
        let world = world * trs_of(n)?.matrix();
        let id = self.scene.nodes.len() as u32;
        self.scene.nodes.push(TransformNode { parent: Some(self.node()), local: Local::Trs(trs_of(n)?), world });
        self.used_as(n, id);
        Ok((id, world))
    }

    fn hanim_joint(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        let (id, world) = self.hanim_node(n, world)?;
        if n.has_tag_name("HAnimJoint")
            && let Some(joints) = self.humanoids.last_mut()
        {
            joints.push((n, id, world));
        }
        self.node_stack.push(id);
        let result = self.children(n, world, depth);
        self.node_stack.pop();
        result
    }

    fn hanim_segment(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        self.children(n, world, depth)?;
        // A segment's displacers move the points of its own `coord`.
        let Some(coord) = hanim_field(self, n, "coord", &["Coordinate", "CoordinateDouble"]) else { return Ok(()) };
        let displacers = self.displacers(n);
        if displacers.is_empty() {
            return Ok(());
        }
        let rest: Vec<Vec3> = coord.field_or("point", Vec::new())?;
        let skin = crate::hanim::Skin::new(self.node(), rest, Vec::new());
        self.add_skin(n, coord, skin, displacers);
        Ok(())
    }

    /// The HAnimDisplacers of a joint or segment.
    fn displacers(&self, n: Node<'a, 'i>) -> Vec<(Node<'a, 'i>, crate::hanim::Displacer)> {
        elements(n)
            .filter_map(|c| self.resolve(c).ok())
            .filter(|c| c.has_tag_name("HAnimDisplacer"))
            .map(|d| {
                let indices: Vec<i32> = d.field_or("coordIndex", Vec::new()).unwrap_or_default();
                let displacer = crate::hanim::Displacer {
                    indices: indices.into_iter().filter(|&i| i >= 0).map(|i| i as u32).collect(),
                    displacements: d.field_or("displacements", Vec::new()).unwrap_or_default(),
                    weight: d.field_or("weight", 0.0).unwrap_or(0.0),
                };
                (d, displacer)
            })
            .collect()
    }

    /// Register `skin` (points of Coordinate `coord`) with every polygon geometry under `root` drawn from them.
    fn add_skin(
        &mut self,
        root: Node<'a, 'i>,
        coord: Node<'a, 'i>,
        mut skin: crate::hanim::Skin,
        displacers: Vec<(Node<'a, 'i>, crate::hanim::Displacer)>,
    ) {
        const MORPHABLE: &[&str] =
            &["IndexedFaceSet", "IndexedTriangleSet", "TriangleSet", "IndexedQuadSet", "QuadSet"];
        let mut geometry: Vec<Node<'a, 'i>> = Vec::new();
        for g in root.descendants().filter(|g| MORPHABLE.contains(&g.tag_name().name())) {
            let Ok(g) = self.resolve(g) else { continue };
            let uses =
                self.child(g, &["Coordinate", "CoordinateDouble"]).ok().flatten().is_some_and(|c| c.id() == coord.id());
            if uses && !geometry.iter().any(|h| h.id() == g.id()) {
                geometry.push(g);
            }
        }
        let def = coord.attribute("DEF").unwrap_or_default();
        skin.morphs = geometry.into_iter().filter_map(|g| self.morph_geometry(g, def)).collect();
        if skin.morphs.is_empty() {
            return;
        }
        let index = self.scene.skins.len() as u32;
        for (k, (d, displacer)) in displacers.into_iter().enumerate() {
            self.displacer_ids.insert(d.id(), (index, k as u32));
            skin.displacers.push(displacer);
        }
        skin.dirty = true;
        self.scene.skins.push(skin);
    }

    /// An HAnimHumanoid: a Transform round its skeleton, its skin bound to the joints, and its motions.
    fn hanim_humanoid(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        let (id, world) = self.hanim_node(n, world)?;
        self.humanoids.push(Vec::new());
        self.node_stack.push(id);
        let result = self.children(n, world, depth);
        self.node_stack.pop();
        let joints = self.humanoids.pop().unwrap_or_default();
        result?;

        // The skin: skinCoord's points, moved by the joints that list them.
        if let Some(coord) = hanim_field(self, n, "skinCoord", &["Coordinate", "CoordinateDouble"]) {
            let points: Vec<Vec3> = coord.field_or("point", Vec::new())?;
            let rest = match hanim_field(self, n, "skinBindingCoords", &[]) {
                Some(b) => Some(b.field_or::<Vec<Vec3>>("point", Vec::new())?).filter(|r| r.len() == points.len()),
                None => None,
            }
            .unwrap_or(points);
            let inv = world.inverse();
            let mut bound = Vec::new();
            let mut displacers = Vec::new();
            for &(j, node, joint_world) in &joints {
                let index: Vec<i32> = j.field_or("skinCoordIndex", Vec::new())?;
                let weight: Vec<f32> = j.field_or("skinCoordWeight", Vec::new())?;
                let w = |k: usize| match weight.len() {
                    1 => weight[0],
                    _ => weight.get(k).copied().unwrap_or(1.0),
                };
                let influence: Vec<(u32, f32)> =
                    index.iter().enumerate().filter(|&(_, &i)| i >= 0).map(|(k, &i)| (i as u32, w(k))).collect();
                if !influence.is_empty() {
                    bound.push((node, inv * joint_world, influence));
                }
                displacers.extend(self.displacers(j));
            }
            if bound.is_empty()
                && displacers.is_empty()
                && joints.iter().any(|(j, ..)| j.attribute("skinCoordIndex").is_some())
            {
                self.scene.report.warn(format!("{}: no joint binds a skin point", n.label()));
            }
            let skin = crate::hanim::Skin::new(id, rest, bound);
            self.add_skin(n, coord, skin, displacers);
        }

        // Motions, matched to the joints by name (or DEF), case and underscores aside.
        let key = |s: &str| {
            let s = s.to_ascii_lowercase();
            s.strip_prefix("hanim_").unwrap_or(&s).replace('_', "")
        };
        let mut by_name: HashMap<String, u32> = HashMap::new();
        for &(j, node, _) in &joints {
            for name in [j.attribute("name"), j.attribute("DEF")].into_iter().flatten() {
                by_name.entry(key(name)).or_insert(node);
            }
        }
        let enabled: Vec<bool> = n.field_or("motionsEnabled", Vec::new())?;
        let motions: Vec<_> =
            elements(n).filter_map(|c| self.resolve(c).ok()).filter(|c| c.has_tag_name("HAnimMotion")).collect();
        for (k, m) in motions.into_iter().enumerate() {
            let values: Vec<f32> = m.field_or("values", Vec::new())?;
            let channels = m.attribute("channels").unwrap_or_default();
            let names = m.attribute("joints").unwrap_or_default();
            let mut motion =
                crate::hanim::Motion::new(channels, names, values, |name| by_name.get(&key(name)).copied());
            motion.enabled = m.field_or("enabled", true)? && enabled.get(k).copied().unwrap_or(true);
            motion.looping = m.field_or("loop", false)?;
            motion.channels_enabled = m.field_or("channelsEnabled", Vec::new())?;
            motion.frame_duration = m.field_or("frameDuration", 0.1f64)?.max(1e-6);
            motion.increment = m.field_or("frameIncrement", 1)?;
            motion.start_frame = m.field_or("startFrame", 0)?.max(0) as usize;
            // An endFrame of 0 below a later startFrame plays backwards (26.3.4); 0 with startFrame 0 is the
            // default, and plays the whole clip.
            if let Some(end) = m.field::<i32>("endFrame")?.filter(|&e| e > 0 || motion.start_frame > 0) {
                motion.end_frame = end.max(0) as usize;
            }
            // Playback starts at startFrame, unless the file gives a frameIndex (26.3.4).
            if let Some(i) = m.field::<i32>("frameIndex")? {
                motion.offset = i64::from(i) - motion.start_frame as i64;
                motion.index0 = i;
            }
            if motion.frames == 0 {
                self.scene.report.warn(format!("{}: no frames (values don't fill the channels)", m.label()));
            }
            self.motion_ids.insert(m.id(), self.scene.motions.len() as u32);
            self.scene.motions.push(motion);
        }

        // HAnimPoses (X3D 4.1): their joints name the humanoid's, with the values to give them.
        let poses: Vec<_> =
            elements(n).filter_map(|c| self.resolve(c).ok()).filter(|c| c.has_tag_name("HAnimPose")).collect();
        for p in poses {
            let mut targets = Vec::new();
            for j in elements(p).filter(|c| c.has_tag_name("HAnimJoint")) {
                let name = j.attribute("name").or(j.attribute("DEF")).unwrap_or_default();
                let Some(&node) = by_name.get(&key(name)) else {
                    self.scene.report.warn(format!("{}: no joint named '{name}' in the humanoid", p.label()));
                    continue;
                };
                if j.attribute("center").is_some() {
                    self.scene.report.approximated("HAnimPose joint center (the skeleton's centres are kept)");
                }
                let values = (
                    j.field_or("rotation", Quat::IDENTITY)?,
                    j.field_or("scale", Vec3::ONE)?,
                    j.field_or("translation", Vec3::ZERO)?,
                );
                targets.push((node, values));
            }
            let rest = targets
                .iter()
                .map(|&(node, v)| match self.scene.nodes[node as usize].local {
                    Local::Trs(t) => (t.rotation, t.scale, t.translation),
                    _ => v,
                })
                .collect();
            self.pose_ids.insert(p.id(), self.scene.poses.len() as u32);
            self.scene.poses.push(crate::hanim::Pose {
                targets,
                rest,
                all_joints: joints.iter().map(|&(_, node, _)| node).collect(),
                enabled: p.field_or("enabled", true)?,
                duration: p.field_or("transitionDuration", 0.0f64)?.max(0.0),
                pending: None,
                running: None,
                active: false,
            });
        }
        Ok(())
    }

    // --- NURBS (nurbs.rs) -----------------------------------------------------

    /// A NurbsCurve, NurbsPositionInterpolator or NurbsOrientationInterpolator's curve (3D control points).
    fn nurbs_curve(&self, c: Node<'a, 'i>) -> Result<Option<crate::nurbs::Curve>> {
        let points = self.points(c)?;
        let weights: Vec<f32> = c.field_or("weight", Vec::new())?;
        let knots: Vec<f32> = c.field_or("knot", Vec::new())?;
        Ok(crate::nurbs::Curve::new(&points, &weights, &knots, c.field_or("order", 3)?, c.field_or("closed", false)?))
    }

    /// A 2D control curve (ContourPolyline2D or NurbsCurve2D) as a polyline.
    fn control_curve_2d(&self, c: Node<'a, 'i>) -> Result<Vec<Vec2>> {
        let c = self.resolve(c)?;
        let points: Vec<Vec2> = match c.field::<Vec<Vec2>>("controlPoint")? {
            Some(p) => p,
            None => c.field_or("point", Vec::new())?,
        };
        if c.has_tag_name("ContourPolyline2D") {
            return Ok(points);
        }
        let p3: Vec<Vec3> = points.iter().map(|p| p.extend(0.0)).collect();
        let weights: Vec<f32> = c.field_or("weight", Vec::new())?;
        let knots: Vec<f32> = c.field_or("knot", Vec::new())?;
        let Some(curve) =
            crate::nurbs::Curve::new(&p3, &weights, &knots, c.field_or("order", 3)?, c.field_or("closed", false)?)
        else {
            return Ok(points);
        };
        let n = crate::nurbs::segments(c.field_or("tessellation", 0)?, points.len());
        Ok(curve.sample(n).into_iter().map(Vec3::truncate).collect())
    }

    /// The surface of a NurbsPatchSurface, NurbsTrimmedSurface or NurbsSurfaceInterpolator (or, with 2D
    /// control points, a NurbsTextureCoordinate).
    fn nurbs_surface(&self, g: Node<'a, 'i>) -> Result<Option<crate::nurbs::Surface>> {
        let points: Vec<Vec3> = if g.has_tag_name("NurbsTextureCoordinate") {
            g.field_or::<Vec<Vec2>>("controlPoint", Vec::new())?.into_iter().map(|p| p.extend(0.0)).collect()
        } else {
            self.points(g)?
        };
        let (weights, u_knot, v_knot): (Vec<f32>, Vec<f32>, Vec<f32>) =
            (g.field_or("weight", Vec::new())?, g.field_or("uKnot", Vec::new())?, g.field_or("vKnot", Vec::new())?);
        let desc = crate::nurbs::SurfaceDesc {
            points: &points,
            weights: &weights,
            u_dimension: g.field_or("uDimension", 0)?,
            v_dimension: g.field_or("vDimension", 0)?,
            u_knot: &u_knot,
            v_knot: &v_knot,
            u_order: g.field_or("uOrder", 3)?,
            v_order: g.field_or("vOrder", 3)?,
            u_closed: g.field_or("uClosed", false)?,
            v_closed: g.field_or("vClosed", false)?,
        };
        Ok(crate::nurbs::Surface::new(&desc))
    }

    /// NURBS geometry, tessellated now. `None` (with a warning) when its control points don't add up.
    fn nurbs_geometry(&mut self, g: Node<'a, 'i>) -> Result<Option<Mesh>> {
        use crate::nurbs::{Patch, segments};
        let warn = |s: &mut Self, why: &str| {
            s.scene.report.warn(format!("{}: {why}; not drawn", g.label()));
            Ok(None)
        };
        match g.name() {
            "NurbsCurve" => {
                let Some(curve) = self.nurbs_curve(g)? else { return warn(self, "fewer than 2 control points") };
                let n = segments(g.field_or("tessellation", 0)?, self.points(g)?.len());
                let points = curve.sample(n);
                let line: Vec<u32> = (0..points.len() as u32).collect();
                Ok(Some(geometry::polylines(&points, &[line], &geometry::Binding::None)))
            }
            "NurbsPatchSurface" | "NurbsTrimmedSurface" => {
                let Some(surface) = self.nurbs_surface(g)? else {
                    return warn(self, "uDimension × vDimension must match the control points (at least 2 × 2)");
                };
                let (du, dv) = surface.dims();
                let tex = match self.child(g, &["NurbsTextureCoordinate", "TextureCoordinate"])? {
                    Some(t) if t.has_tag_name("NurbsTextureCoordinate") => self.nurbs_surface(t)?,
                    Some(t) => {
                        // Plain texture coordinates, one per control point: a surface of the same shape.
                        let st: Vec<Vec2> = t.field_or("point", Vec::new())?;
                        let pts: Vec<Vec3> = st.iter().map(|p| p.extend(0.0)).collect();
                        let (u_knot, v_knot): (Vec<f32>, Vec<f32>) =
                            (g.field_or("uKnot", Vec::new())?, g.field_or("vKnot", Vec::new())?);
                        crate::nurbs::Surface::new(&crate::nurbs::SurfaceDesc {
                            points: &pts,
                            u_dimension: du as i32,
                            v_dimension: dv as i32,
                            u_knot: &u_knot,
                            v_knot: &v_knot,
                            u_order: g.field_or("uOrder", 3)?,
                            v_order: g.field_or("vOrder", 3)?,
                            ..Default::default()
                        })
                    }
                    None => None,
                };
                let mut trim = Vec::new();
                for c in elements(g) {
                    let c = self.resolve(c)?;
                    if c.has_tag_name("Contour2D") {
                        let mut ring: Vec<Vec2> = Vec::new();
                        for part in elements(c) {
                            for p in self.control_curve_2d(part)? {
                                if ring.last().is_none_or(|q| q.distance_squared(p) > 1e-12) {
                                    ring.push(p);
                                }
                            }
                        }
                        if ring.len() > 1 && ring[0].distance_squared(ring[ring.len() - 1]) < 1e-12 {
                            ring.pop();
                        }
                        trim.push(ring);
                    }
                }
                let (u_segments, v_segments) = crate::nurbs::fit_grid(
                    segments(g.field_or("uTessellation", 0)?, du),
                    segments(g.field_or("vTessellation", 0)?, dv),
                );
                let patch = Patch { surface, tex, u_segments, v_segments, ccw: g.field_or("ccw", true)?, trim };
                Ok(Some(patch.mesh()))
            }
            "NurbsSweptSurface" | "NurbsSwungSurface" => {
                let swept = g.has_tag_name("NurbsSweptSurface");
                let mut curves_2d = Vec::new();
                let mut trajectory = None;
                for c in elements(g) {
                    let c = self.resolve(c)?;
                    match c.name() {
                        "ContourPolyline2D" | "NurbsCurve2D" => curves_2d.push((c.attribute("containerField"), c)),
                        "NurbsCurve" => trajectory = Some(c),
                        _ => {}
                    }
                }
                let field = |name: &str, nth: usize| {
                    curves_2d.iter().find(|(f, _)| *f == Some(name)).or_else(|| curves_2d.get(nth)).map(|&(_, c)| c)
                };
                let (rows, cols, points) = if swept {
                    let (Some(cross), Some(path)) = (field("crossSectionCurve", 0), trajectory) else {
                        return warn(self, "needs a crossSectionCurve and a trajectoryCurve");
                    };
                    let cross = self.control_curve_2d(cross)?;
                    let Some(curve) = self.nurbs_curve(path)? else {
                        return warn(self, "its trajectoryCurve has too few points");
                    };
                    if cross.len() < 2 {
                        return warn(self, "its crossSectionCurve has too few points");
                    }
                    let cross = crate::nurbs::thin(&cross, crate::nurbs::MAX_GRID / 2);
                    let along = segments(path.field_or("tessellation", 0)?, self.points(path)?.len());
                    let spine = curve.sample(along.min(crate::nurbs::MAX_GRID / cross.len() - 1).max(1));
                    let (points, ..) = extrude(&cross, &spine, &[Vec2::ONE], &[Quat::IDENTITY]);
                    (spine.len(), cross.len(), points)
                } else {
                    let (Some(profile), Some(path)) = (field("profileCurve", 0), field("trajectoryCurve", 1)) else {
                        return warn(self, "needs a profileCurve and a trajectoryCurve");
                    };
                    let (profile, path) = (self.control_curve_2d(profile)?, self.control_curve_2d(path)?);
                    if profile.len() < 2 || path.len() < 2 {
                        return warn(self, "its curves have too few points");
                    }
                    let (rows, cols) = crate::nurbs::fit_grid(path.len() - 1, profile.len() - 1);
                    let (profile, path) = (crate::nurbs::thin(&profile, cols + 1), crate::nurbs::thin(&path, rows + 1));
                    (path.len(), profile.len(), crate::nurbs::swung(&profile, &path))
                };
                let id = |i: usize, j: usize| (i * cols + j) as u32;
                let faces = (0..rows - 1)
                    .flat_map(|i| (0..cols - 1).map(move |j| (i, j)))
                    .map(|(i, j)| vec![id(i, j), id(i, j + 1), id(i + 1, j + 1), id(i + 1, j)])
                    .collect();
                let polys = Polygons {
                    points,
                    faces,
                    ccw: g.field_or("ccw", true)?,
                    crease_angle: std::f32::consts::PI,
                    ..Default::default()
                };
                Ok(Some(polys.tessellate()))
            }
            _ => Ok(None),
        }
    }

    /// A node a Script field holds, with what is inside it (a few levels down, at most `budget` nodes).
    fn node_ref(&mut self, n: Node<'a, 'i>, depth: usize, budget: &mut usize) -> Option<crate::scene::NodeRef> {
        if *budget == 0 || depth > 4 {
            return None;
        }
        *budget -= 1;
        let n = self.resolve(n).ok()?;
        let def = n.attribute("DEF").unwrap_or_default().to_owned();
        // A Script inside a Script's field is not run through this one (and building it here could loop).
        let anim = if n.has_tag_name("Script") { None } else { self.anim_node_of(n, &def) };
        let mut kids: Vec<(String, bool, Vec<crate::scene::NodeRef>)> = Vec::new();
        for c in elements(n) {
            if matches!(c.name(), "ROUTE" | "field" | "fieldValue" | "IS") {
                continue;
            }
            let Ok(r) = self.resolve(c) else { continue };
            let field =
                c.attribute("containerField").map_or_else(|| default_container(r.name()).to_owned(), str::to_owned);
            let Some(kid) = self.node_ref(c, depth + 1, budget) else { continue };
            match kids.iter_mut().find(|(f, ..)| *f == field) {
                Some((_, _, v)) => v.push(kid),
                None => {
                    let mf = matches!(field.as_str(), "children" | "texture" | "shaders" | "parts" | "layers");
                    kids.push((field, mf, vec![kid]));
                }
            }
        }
        Some(crate::scene::NodeRef { anim, def, type_name: n.name().to_owned(), kids })
    }

    /// A Text's strings and its FontStyle (or ScreenFontStyle).
    fn text_layout(&mut self, g: Node<'a, 'i>) -> Result<crate::text::TextLayout> {
        use crate::text::{FontStyle, TextLayout};
        let mut style = FontStyle::default();
        if let Some(fs) = self.child(g, &["FontStyle", "ScreenFontStyle"])? {
            // ScreenFontStyle: built 1 unit tall, then sized on the screen by a `Local::Screen` node (`shape`).
            style.size = if fs.has_tag_name("ScreenFontStyle") { 1.0 } else { fs.field_or("size", 1.0f32)? };
            style.spacing = fs.field_or("spacing", 1.0f32)?;
            style.horizontal = fs.field_or("horizontal", true)?;
            style.left_to_right = fs.field_or("leftToRight", true)?;
            style.top_to_bottom = fs.field_or("topToBottom", true)?;
            let family: Vec<String> = fs.field_or("family", vec!["SERIF".to_owned()])?;
            let justify: Vec<String> = fs.field_or("justify", vec!["BEGIN".to_owned()])?;
            // SFString: bare in XML (`style='BOLD'`), sometimes quoted.
            let st = fs.attribute("style").unwrap_or("PLAIN").trim().trim_matches('"').to_owned();
            style = style.with_names(&family, &st, &justify);
            style.font = self.library_font(&family);
        }
        Ok(TextLayout {
            strings: g.field_or("string", Vec::new())?,
            length: g.field_or("length", Vec::new())?,
            max_extent: g.field_or("maxExtent", 0.0f32)?,
            style,
        })
    }

    /// The FontLibrary font (X3D 4.1) FontStyle.family names, if the first family it names that anyone has
    /// is in a library rather than built in. Libraries anywhere in the file count; each loads once.
    fn library_font(&mut self, family: &[String]) -> Option<crate::text::LoadedFont> {
        if self.fonts.is_none() {
            let libs = self.font_libraries.clone();
            let mut fonts = Vec::new();
            for lib in libs {
                if !lib.field_or("load", true).unwrap_or(true) {
                    continue;
                }
                let alias = lib.attribute("family").unwrap_or("").trim().trim_matches('"').to_owned();
                let urls: Vec<String> = lib.field_or("url", Vec::new()).unwrap_or_default();
                let mut tried = Vec::new();
                let mut found = None;
                for url in &urls {
                    let shown = if url.starts_with("data:") { "a data: url" } else { url.as_str() };
                    let bytes = match (data_url_bytes(url), self.dir) {
                        (Some(b), _) => Some(b),
                        (None, Some(dir)) if !url.contains("://") => std::fs::read(dir.join(url)).ok(),
                        _ => None,
                    };
                    match bytes.map(|b| crate::text::LoadedFont::new(b, &alias)) {
                        Some(Ok(f)) => {
                            found = Some(f);
                            break;
                        }
                        Some(Err(e)) => tried.push(format!("{shown} ({e})")),
                        None => tried.push(format!("{shown} (not read)")),
                    }
                }
                match found {
                    Some(f) => fonts.push(f),
                    None => self.scene.report.warn(format!("{}: no font loaded from {tried:?}", lib.label())),
                }
            }
            self.fonts = Some(fonts);
        }
        let fonts = self.fonts.as_ref()?;
        for name in family {
            let name = name.trim();
            if matches!(name.to_ascii_uppercase().as_str(), "SERIF" | "SANS" | "TYPEWRITER") {
                return None;
            }
            if let Some(f) = fonts.iter().find(|f| f.family.eq_ignore_ascii_case(name)) {
                return Some(f.clone());
            }
        }
        None
    }

    fn points(&self, g: Node<'a, 'i>) -> Result<Vec<Vec3>> {
        match self.child(g, &["Coordinate", "CoordinateDouble", "GeoCoordinate"])? {
            Some(c) if c.has_tag_name("GeoCoordinate") => self.geo_coordinate(c),
            Some(c) => c.field_or("point", Vec::new()),
            None => Ok(Vec::new()),
        }
    }

    /// FogCoordinate (19775-1 24.4.2): each point's fog depth, 0 clear to 1 all fog, in place of its
    /// distance from the eye. Depths follow the geometry's points (an ElevationGrid's grid points), so
    /// each vertex takes the depth of the point it stands on. They ride in `texcoord[2]`, which only
    /// 3D texture coordinates and TextureCoordinateGenerator use: with those the depths are dropped.
    fn fog_coordinates(&mut self, g: Node<'a, 'i>, mesh: &mut Mesh) -> Result<()> {
        let Some(fc) = self.child(g, &["FogCoordinate"])? else { return Ok(()) };
        let depth: Vec<f32> = fc.field_or("depth", Vec::new())?;
        if depth.is_empty() {
            return Ok(());
        }
        if mesh.vertices.iter().any(|v| v.texcoord[2] != 0.0)
            || self.child(g, TEXCOORD_NODES)?.is_some_and(|t| {
                matches!(t.name(), "TextureCoordinate3D" | "TextureCoordinate4D" | "TextureCoordinateGenerator")
            })
        {
            self.scene.report.approximated("FogCoordinate beside 3D texture coordinates (distance fog is used)");
            return Ok(());
        }
        let points = if g.has_tag_name("ElevationGrid") {
            let nx = g.field_or::<i32>("xDimension", 0)?.max(0) as usize;
            let nz = g.field_or::<i32>("zDimension", 0)?.max(0) as usize;
            let (dx, dz): (f32, f32) = (g.field_or("xSpacing", 1.0)?, g.field_or("zSpacing", 1.0)?);
            let heights: Vec<f32> = g.field_or("height", Vec::new())?;
            (0..nz.min(depth.len()))
                .flat_map(|j| (0..nx).map(move |i| (i, j)))
                .take(depth.len())
                .map(|(i, j)| Vec3::new(i as f32 * dx, heights.get(i + j * nx).copied().unwrap_or(0.0), j as f32 * dz))
                .collect()
        } else {
            self.points(g)?
        };
        // 🦀 Keyed by the exact bits: tessellation copies positions, it never recomputes them.
        let key = |p: [f32; 3]| p.map(f32::to_bits);
        let by_point: HashMap<[u32; 3], f32> =
            points.iter().zip(&depth).map(|(p, &d)| (key(p.to_array()), d.clamp(0.0, 1.0))).collect();
        let mut missed = 0usize;
        for v in &mut mesh.vertices {
            match by_point.get(&key(v.position)) {
                Some(&d) => v.texcoord[2] = d,
                None => missed += 1,
            }
        }
        if missed > 0 {
            self.scene.report.warn(format!(
                "{}: {missed} vertices have no FogCoordinate depth (fewer depths than points); they are clear",
                g.label()
            ));
        }
        mesh.fog_coords = true;
        Ok(())
    }

    /// MultiTextureCoordinate's second to fourth sets, each with its generator mode (other than COORD).
    fn extra_texcoord_sets(
        &mut self,
        g: Node<'a, 'i>,
        points: &[Vec3],
    ) -> Result<Vec<(Vec<Vec3>, Option<crate::scene::TexGenMode>)>> {
        let Some(tc) = self.child(g, TEXCOORD_NODES)? else { return Ok(Vec::new()) };
        if !tc.has_tag_name("MultiTextureCoordinate") {
            return Ok(Vec::new());
        }
        let sets: Vec<_> = elements(tc).collect();
        if sets.len() > crate::scene::MAX_TEXCOORD_SETS {
            self.scene.report.warn(format!(
                "{}: {} texture coordinate sets; stages past the fourth read the fourth",
                tc.label(),
                sets.len()
            ));
        }
        let mut out = Vec::new();
        for s in sets.into_iter().skip(1).take(crate::scene::MAX_TEXCOORD_SETS - 1) {
            let s = self.resolve(s)?;
            let mode = if s.has_tag_name("TextureCoordinateGenerator") {
                crate::scene::TexGenMode::parse(s.attribute("mode").unwrap_or("SPHERE"))
            } else {
                None
            };
            out.push((self.texcoord_values(s, points)?.unwrap_or_default(), mode));
        }
        Ok(out)
    }

    /// X3D 4.1 `Tangent`: one (x, y, z, w) per coordinate, w the bitangent's sign (±1, as glTF). Three
    /// values per tangent are read with w = 1.
    fn tangents(&mut self, g: Node<'a, 'i>, points: usize) -> Result<Option<Vec<[f32; 4]>>> {
        let Some(t) = self.child(g, &["Tangent"])? else { return Ok(None) };
        let v: Vec<f32> = t.field_or("vector", Vec::new())?;
        let four = v.len() == points * 4 || (v.len() % 4 == 0 && v.len() % 3 != 0);
        let out: Vec<[f32; 4]> = if four {
            v.chunks_exact(4).map(|c| [c[0], c[1], c[2], if c[3] < 0.0 { -1.0 } else { 1.0 }]).collect()
        } else {
            v.chunks_exact(3).map(|c| [c[0], c[1], c[2], 1.0]).collect()
        };
        if out.len() < points {
            self.scene.report.warn(format!(
                "{}: {} tangents for {points} coordinates; the rest use the derived frame",
                t.label(),
                out.len()
            ));
        }
        Ok(Some(out))
    }

    /// A TextureCoordinateGenerator's mode, other than COORD, for the vertex shader. In a
    /// MultiTextureCoordinate, the first set's.
    fn texgen(&mut self, g: Node<'a, 'i>, mesh: &mut Mesh) -> Result<()> {
        let Some(mut tc) = self.child(g, TEXCOORD_NODES)? else { return Ok(()) };
        if tc.has_tag_name("MultiTextureCoordinate") {
            match elements(tc).next() {
                Some(first) => tc = self.resolve(first)?,
                None => return Ok(()),
            }
        }
        if !tc.has_tag_name("TextureCoordinateGenerator") {
            return Ok(());
        }
        let Some(mode) = crate::scene::TexGenMode::parse(tc.attribute("mode").unwrap_or("SPHERE")) else {
            return Ok(());
        };
        use crate::scene::TexGenMode as M;
        let given: Vec<f32> = tc.field_or("parameter", Vec::new())?;
        let at = |i: usize, d: f32| given.get(i).copied().filter(|x| x.is_finite()).unwrap_or(d);
        let parameter = match mode {
            M::Noise | M::NoiseEye => [at(0, 1.0), at(1, 1.0), at(2, 1.0), at(3, 0.0), at(4, 0.0), at(5, 0.0)],
            M::SphereReflect => [at(0, 1.0), 0.0, 0.0, 0.0, 0.0, 0.0],
            M::SphereReflectLocal => [at(0, 1.0), at(1, 0.0), at(2, 0.0), at(3, 10.0), 0.0, 0.0],
            _ => [0.0; 6],
        };
        mesh.texgen = Some(crate::scene::TexGen { mode, parameter });
        Ok(())
    }

    /// Color (RGB) or ColorRGBA (RGBA) → RGBA.
    fn colors(&self, g: Node<'a, 'i>) -> Result<Option<Vec<Vec4>>> {
        Ok(match self.child(g, &["Color", "ColorRGBA"])? {
            Some(c) if c.has_tag_name("Color") => {
                let rgb: Vec<Vec3> = c.field_or("color", Vec::new())?;
                Some(rgb.into_iter().map(|c| c.extend(1.0)).collect())
            }
            Some(c) => Some(c.field_or("color", Vec::new())?),
            None => None,
        })
    }

    /// Texture coordinates for each point: explicit ones, or positions for
    /// `TextureCoordinateGenerator` (the texture matrix then projects them).
    fn texcoords(&mut self, g: Node<'a, 'i>, points: &[Vec3]) -> Result<Option<Vec<Vec3>>> {
        let Some(mut tc) = self.child(g, TEXCOORD_NODES)? else {
            return Ok(None);
        };
        if tc.has_tag_name("MultiTextureCoordinate") {
            match elements(tc).next() {
                Some(first) => tc = self.resolve(first)?,
                None => return Ok(None),
            }
        }
        self.texcoord_values(tc, points)
    }

    /// One texture coordinate node's values: points for TextureCoordinate(3D, 4D), positions for a generator.
    fn texcoord_values(&mut self, tc: Node<'a, 'i>, points: &[Vec3]) -> Result<Option<Vec<Vec3>>> {
        Ok(Some(match tc.name() {
            "TextureCoordinate" => {
                let st: Vec<Vec2> = tc.field_or("point", Vec::new())?;
                st.into_iter().map(|p| p.extend(0.0)).collect()
            }
            "TextureCoordinate3D" => tc.field_or("point", Vec::new())?,
            // Homogeneous (s, t, r, q): divided through, as the texture lookup would.
            "TextureCoordinate4D" => {
                let p: Vec<Vec4> = tc.field_or("point", Vec::new())?;
                p.into_iter().map(|p| if p.w.abs() > 1e-12 { p.truncate() / p.w } else { p.truncate() }).collect()
            }
            "TextureCoordinateGenerator" => {
                // COORD is the position itself; the other modes are made on the GPU (see `texgen`), which
                // reads the position and normal, so these stand in until then.
                let mode = tc.attribute("mode").unwrap_or("SPHERE");
                if mode != "COORD" && crate::scene::TexGenMode::parse(mode).is_none() {
                    self.scene.report.warn(format!("TextureCoordinateGenerator: unknown mode '{mode}', used as COORD"));
                }
                points.to_vec()
            }
            _ => return Ok(None),
        }))
    }

    fn normals(&self, g: Node<'a, 'i>) -> Result<Vec<Vec3>> {
        match self.child(g, &["Normal"])? {
            Some(n) => n.field_or("vector", Vec::new()),
            None => Ok(Vec::new()),
        }
    }

    /// Attach colours/normals and check indices; shared by every polygon geometry.
    fn finish_polygons(
        &mut self,
        g: Node<'a, 'i>,
        points: Vec<Vec3>,
        faces: Vec<Vec<u32>>,
        index: &Indices,
        crease_angle: f32,
    ) -> Result<Polygons> {
        let at = |e: IndexError| g.invalid(e.to_string());
        // 🦀 Destructuring a struct into local names in one `let`.
        let Indices { color: color_index, normal: normal_index, tex: tex_index } = *index;
        let texcoords = match self.texcoords(g, &points)? {
            Some(values) => geometry::bind(&values, true, tex_index, &faces, "texCoord").map_err(at)?,
            None => geometry::Binding::None,
        };
        let colors = self.colors(g)?.unwrap_or_default();
        let normals = self.normals(g)?;
        let colors =
            geometry::bind(&colors, g.field_or("colorPerVertex", true)?, color_index, &faces, "color").map_err(at)?;
        let normals = geometry::bind(&normals, g.field_or("normalPerVertex", true)?, normal_index, &faces, "normal")
            .map_err(at)?;
        self.pending_sets.clear();
        for (values, mode) in self.extra_texcoord_sets(g, &points)? {
            let b = geometry::bind(&values, true, tex_index, &faces, "texCoord").map_err(at)?;
            self.pending_sets.push((b, mode));
        }
        let polys = Polygons { points, faces, colors, normals, texcoords, ccw: g.field_or("ccw", true)?, crease_angle };
        polys.validate().map_err(at)?;
        Ok(polys)
    }

    fn indexed_face_set(&mut self, g: Node<'a, 'i>) -> Result<Polygons> {
        let coord_index: Vec<i32> = g.field_or("coordIndex", Vec::new())?;
        let faces = to_faces(&coord_index);
        self.finish_polygons(
            g,
            self.points(g)?,
            faces,
            &Indices {
                color: &g.field_or::<Vec<i32>>("colorIndex", Vec::new())?,
                normal: &g.field_or::<Vec<i32>>("normalIndex", Vec::new())?,
                tex: &g.field_or::<Vec<i32>>("texCoordIndex", Vec::new())?,
            },
            g.field_or("creaseAngle", 0.0)?,
        )
    }

    /// All the TriangleSet/Fan/Strip/Quad variants become triangle (or quad) faces.
    fn triangle_family(&mut self, g: Node<'a, 'i>) -> Result<Polygons> {
        let points = self.points(g)?;
        let name = g.name();
        let indexed = name.starts_with("Indexed");
        let index: Vec<u32> = if indexed {
            let raw: Vec<i32> = g.field_or("index", Vec::new())?;
            // Strip/fan sets keep their -1 separators; handled below.
            raw.iter().map(|&i| if i < 0 { u32::MAX } else { i as u32 }).collect()
        } else {
            (0..points.len() as u32).collect()
        };
        let runs = |counts: &[i32]| -> Vec<Vec<u32>> {
            let mut out = Vec::new();
            let mut start = 0usize;
            for &c in counts {
                let c = c.max(0) as usize;
                out.push(index.get(start..start + c).unwrap_or(&[]).to_vec());
                start += c;
            }
            out
        };
        let separated = || -> Vec<Vec<u32>> {
            index.split(|&i| i == u32::MAX).filter(|r| !r.is_empty()).map(<[u32]>::to_vec).collect()
        };
        let faces: Vec<Vec<u32>> = match name {
            "TriangleSet" | "IndexedTriangleSet" => index.chunks_exact(3).map(<[u32]>::to_vec).collect(),
            "QuadSet" | "IndexedQuadSet" => index.chunks_exact(4).map(<[u32]>::to_vec).collect(),
            "TriangleFanSet" | "IndexedTriangleFanSet" => {
                let fans = if indexed { separated() } else { runs(&g.field_or("fanCount", Vec::new())?) };
                fans.iter()
                    .flat_map(|f| (1..f.len().saturating_sub(1)).map(move |k| vec![f[0], f[k], f[k + 1]]))
                    .collect()
            }
            _ => {
                let strips = if indexed { separated() } else { runs(&g.field_or("stripCount", Vec::new())?) };
                strips
                    .iter()
                    .flat_map(|s| {
                        (0..s.len().saturating_sub(2)).map(move |k| {
                            // Every other strip triangle is wound the other way.
                            if k % 2 == 0 { vec![s[k], s[k + 1], s[k + 2]] } else { vec![s[k + 1], s[k], s[k + 2]] }
                        })
                    })
                    .collect()
            }
        };
        self.finish_polygons(g, points, faces, &Indices::default(), 0.0)
    }

    fn elevation_grid(&mut self, g: Node<'a, 'i>) -> Result<Polygons> {
        let nx = g.field_or::<i32>("xDimension", 0)?.max(0) as usize;
        let nz = g.field_or::<i32>("zDimension", 0)?.max(0) as usize;
        let (dx, dz): (f32, f32) = (g.field_or("xSpacing", 1.0)?, g.field_or("zSpacing", 1.0)?);
        let mut heights: Vec<f32> = g.field_or("height", Vec::new())?;
        if heights.len() < nx * nz {
            self.scene.report.warn(format!(
                "{}: {} heights for a {nx}×{nz} grid; the missing ones are 0",
                g.label(),
                heights.len()
            ));
            heights.resize(nx * nz, 0.0);
        }
        let points = (0..nz)
            .flat_map(|j| (0..nx).map(move |i| (i, j)))
            .map(|(i, j)| Vec3::new(i as f32 * dx, heights[i + j * nx], j as f32 * dz))
            .collect();
        let id = |i: usize, j: usize| (i + j * nx) as u32;
        let faces = (0..nz.saturating_sub(1))
            .flat_map(|j| (0..nx.saturating_sub(1)).map(move |i| (i, j)))
            .map(|(i, j)| vec![id(i, j), id(i, j + 1), id(i + 1, j + 1), id(i + 1, j)])
            .collect();
        self.finish_polygons(g, points, faces, &Indices::default(), g.field_or("creaseAngle", 0.0)?)
    }

    /// Extrusion (19775-1 13.3.5): the cross-section swept along the spine, turned to each joint's
    /// spine-aligned cross-section plane (SCP), then scaled and turned by `scale` and `orientation`.
    fn extrusion(&mut self, g: Node<'a, 'i>) -> Result<Polygons> {
        let square = [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].map(Vec2::from).to_vec();
        let cross: Vec<Vec2> = g.field_or("crossSection", square)?;
        let spine: Vec<Vec3> = g.field_or("spine", vec![Vec3::ZERO, Vec3::Y])?;
        let scale: Vec<Vec2> = g.field_or("scale", vec![Vec2::ONE])?;
        let turn: Vec<Quat> = g.field_or("orientation", vec![Quat::IDENTITY])?;
        let (n, m) = (spine.len(), cross.len());
        if n < 2 || m < 2 {
            return Err(g.invalid("an Extrusion needs at least 2 spine and 2 crossSection points"));
        }
        let (points, closed, cross_closed) = extrude(&cross, &spine, &scale, &turn);
        let id = |i: usize, j: usize| (i * m + j) as u32;
        let mut faces: Vec<Vec<u32>> = (0..n - 1)
            .flat_map(|i| (0..m - 1).map(move |j| (i, j)))
            .map(|(i, j)| vec![id(i, j), id(i, j + 1), id(i + 1, j + 1), id(i + 1, j)])
            .collect();
        let rim = if cross_closed { m - 1 } else { m };
        if !closed && rim > 2 {
            if g.field_or("beginCap", true)? {
                faces.push((0..rim).rev().map(|j| id(0, j)).collect());
            }
            if g.field_or("endCap", true)? {
                faces.push((0..rim).map(|j| id(n - 1, j)).collect());
            }
        }
        self.finish_polygons(g, points, faces, &Indices::default(), g.field_or("creaseAngle", 0.0)?)
    }

    /// `InstancedShapes` (a project extension, not in X3D 4.0): its children drawn once per `translation`,
    /// with optional `rotation`, `scale` and `color` per instance. The renderer batches the copies.
    fn instanced_shapes(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        let at: Vec<Vec3> = n.field_or("translation", Vec::new())?;
        let turn: Vec<Quat> = n.field_or("rotation", Vec::new())?;
        let size: Vec<Vec3> = n.field_or("scale", Vec::new())?;
        let color: Vec<Vec3> = n.field_or("color", Vec::new())?;
        for (i, &translation) in at.iter().enumerate() {
            let trs = Trs {
                translation,
                rotation: turn.get(i).copied().unwrap_or(Quat::IDENTITY),
                scale: size.get(i).copied().unwrap_or(Vec3::ONE),
                scale_orientation: Quat::IDENTITY,
                center: Vec3::ZERO,
            };
            let id = self.scene.nodes.len() as u32;
            let placed = world * trs.matrix();
            self.scene.nodes.push(TransformNode { parent: Some(self.node()), local: Local::Trs(trs), world: placed });
            self.node_stack.push(id);
            let from = self.scene.draws.len();
            let result = self.children(n, placed, depth);
            self.node_stack.pop();
            result?;
            if let Some(&c) = color.get(i) {
                for d in &mut self.scene.draws[from..] {
                    if d.material.unlit {
                        d.material.emissive = c;
                    } else {
                        d.material.diffuse = c;
                    }
                    d.material_id = self.scene.materials.len() as u32;
                    self.scene.materials.push(d.material.clone());
                }
            }
        }
        Ok(())
    }

    /// GaussianSplats (X3D 4.1): positions, orientations, scales, opacities and the degree-0 colour.
    fn gaussian_splats(&mut self, g: Node<'a, 'i>) -> Result<()> {
        const SH0: f32 = 0.282_094_8;
        let mut position: Vec<Vec3> = g.field_or("positions", Vec::new())?;
        let mut orientation: Vec<Vec4> = g.field_or("orientations", Vec::new())?;
        let mut scales: Vec<Vec3> = g.field_or("scales", Vec::new())?;
        let mut opacity: Vec<f32> = g.field_or("opacities", Vec::new())?;
        let mut sh: Vec<Vec3> = g.field_or("sphericalHarmonicsDegree0Coef0", Vec::new())?;
        let mut cloud = crate::SplatCloud {
            node: self.node(),
            def: g.attribute("DEF").unwrap_or_default().to_owned(),
            ..Default::default()
        };
        // Higher SH bands as X3D 4.1 writes them: sphericalHarmonicsDegree{d}Coef{c}, an MFVec3f each.
        let bands: Vec<Vec<Vec3>> = (1..=3u8)
            .flat_map(|d| (0..2 * d as usize + 1).map(move |c| (d, c)))
            .map(|(d, c)| g.field_or(&format!("sphericalHarmonicsDegree{d}Coef{c}"), Vec::new()))
            .collect::<Result<_>>()?;
        let have = bands.iter().take_while(|b| b.len() == position.len() && !position.is_empty()).count();
        cloud.sh_degree = match have {
            15.. => 3,
            8.. => 2,
            3.. => 1,
            _ => 0,
        };
        let k = crate::spz_sh_count(cloud.sh_degree);
        if k > 0 {
            cloud.sh = (0..position.len()).flat_map(|i| bands[..k].iter().flat_map(move |b| b[i].to_array())).collect();
        }
        // Project extension: `url` names an .spz file (SPZ v2/v3), loaded when the node has no positions.
        let urls: Vec<String> = g.field_or("url", Vec::new())?;
        if position.is_empty() && !urls.is_empty() {
            #[cfg(feature = "gzip")]
            {
                // A file next to the scene, else one the host provided (`spz::provide`, the browser build).
                let on_disk = self.dir.and_then(|dir| {
                    urls.iter().filter(|u| !u.contains("://")).map(|u| dir.join(u)).find(|p| p.is_file())
                });
                let (path, bytes) = if let Some(path) = on_disk {
                    let b = std::fs::read(&path).map_err(|source| Error::Io { path: path.clone(), source })?;
                    (path, std::sync::Arc::new(b))
                } else if let Some((u, b)) = urls.iter().find_map(|u| crate::spz::provided(u).map(|b| (u, b))) {
                    (PathBuf::from(u), b)
                } else {
                    self.scene.report.warn(format!("{}: no file among {urls:?}", g.label()));
                    return Ok(());
                };
                match crate::spz::decode(&bytes) {
                    Ok(z) => {
                        position = z.positions.iter().map(|p| Vec3::from_array(*p)).collect();
                        orientation = z.rotations.iter().map(|q| Vec4::from_array(*q)).collect();
                        scales = z.scales.iter().map(|s| Vec3::from_array(*s)).collect();
                        opacity = z.opacities;
                        sh = z.dc.iter().map(|c| Vec3::from_array(*c)).collect();
                        cloud.sh_degree = z.sh_degree;
                        cloud.sh = z.sh;
                    }
                    Err(e) => {
                        self.scene.report.warn(format!("{}: {e}", path.display()));
                        return Ok(());
                    }
                }
            }
            #[cfg(not(feature = "gzip"))]
            {
                self.scene.report.unsupported("GaussianSplats url (built without the gzip feature)");
                return Ok(());
            }
        }
        if position.is_empty() {
            return Ok(());
        }
        for i in 0..position.len() {
            let s = scales.get(i).copied().unwrap_or(Vec3::ONE);
            // X3D 4.1 `orientations` is MFQuaternion, x y z w (as X_ITE, glTF KHR_gaussian_splatting).
            let turn = orientation
                .get(i)
                .and_then(|r| r.try_normalize())
                .map_or(glam::Quat::IDENTITY, |r| glam::Quat::from_xyzw(r.x, r.y, r.z, r.w));
            cloud.rotation.push(turn.to_array());
            cloud.scale.push(s);
            let (long, unit) = if s.x >= s.y && s.x >= s.z {
                (s.x, Vec3::X)
            } else if s.y >= s.z {
                (s.y, Vec3::Y)
            } else {
                (s.z, Vec3::Z)
            };
            let width = ((s.x + s.y + s.z - long) / 2.0).max(1e-9);
            cloud.axis.push((turn * unit * (long / width)).extend(width).into());
            // Display-referred colour, as the node's colorSpace default says; the renderer works in linear.
            let c = sh.get(i).map_or(Vec3::ONE, |c| (Vec3::splat(0.5) + *c * SH0).clamp(Vec3::ZERO, Vec3::ONE));
            let alpha = opacity.get(i).copied().unwrap_or(1.0);
            cloud.color.push(c.powf(2.2).extend(alpha).into());
            cloud.display.push(c.extend(alpha).into());
        }
        for m in g.children().filter(|c| c.has_tag_name("MetadataFloat")) {
            let values: Vec<f32> = m.field_or("value", Vec::new())?;
            match m.attribute("name") {
                Some("velocity") => cloud.velocity = values.chunks_exact(3).map(Vec3::from_slice).collect(),
                Some("mass") => cloud.mass = values,
                Some("softening") => cloud.softening = values.first().copied().unwrap_or(0.0),
                Some("stretch") => {
                    if let [a, b, c] = values[..] {
                        cloud.stretch = [a, b, c];
                    }
                }
                _ => {}
            }
        }
        let asks = g.children().any(|m| {
            m.has_tag_name("MetadataString")
                && m.attribute("name") == Some("draw")
                && m.attribute("value").is_some_and(|v| v.contains("additive"))
        });
        cloud.additive = asks || !cloud.mass.is_empty();
        cloud.position = position;
        cloud.label = self.label(g, "GaussianSplats");
        self.splat_of.insert(g.id(), self.scene.splats.len() as u32);
        self.scene.splats.push(cloud);
        Ok(())
    }

    /// ParticleSystem (19775-1 clause 40): point, cone and explosion emitters; force, wind and bounded physics.
    fn particle_system(&mut self, g: Node<'a, 'i>) -> Result<()> {
        use crate::scene::{EmitterShape, ParticleGeometry};
        let mut appearance = None;
        let mut p = ParticleSystem {
            node: self.node(),
            count: g.field_or("maxParticles", 200)?.max(0) as u32,
            life: g.field_or("particleLifetime", 5.0f32)?.max(0.02),
            life_variation: g.field_or("lifetimeVariation", 0.25)?,
            position: Vec3::ZERO,
            direction: Vec3::Y,
            cos_cone: -1.0,
            speed: 0.0,
            variation: 0.25,
            acceleration: Vec3::ZERO,
            wind: Vec3::ZERO,
            drag: 0.0,
            size: g.field_or("particleSize", Vec2::splat(0.02))?,
            color: Vec3::ONE,
            alpha: 1.0,
            ramp: Vec::new(),
            emitter: EmitterShape::Point,
            bounds: Vec::new(),
            geometry: ParticleGeometry::Quad,
            texture: None,
            tex_ramp: Vec::new(),
        };
        if !g.field_or("enabled", true)? || p.count == 0 {
            return Ok(());
        }
        p.geometry = match g.attribute("geometryType").unwrap_or("QUAD") {
            "TRIANGLE" => ParticleGeometry::Triangle,
            "LINE" => ParticleGeometry::Line,
            "POINT" => ParticleGeometry::Point,
            "GEOMETRY" => {
                self.scene.report.approximated("ParticleSystem geometryType GEOMETRY (drawn as quads)");
                ParticleGeometry::Quad
            }
            _ => ParticleGeometry::Quad,
        };
        let mut force = Vec3::ZERO;
        let mut mass = 0.0f32;
        let mut tex_coords: Option<Vec<Vec2>> = None;
        for c in elements(g) {
            let c = self.resolve(c)?;
            match c.tag_name().name() {
                kind @ ("ConeEmitter" | "PointEmitter" | "ExplosionEmitter" | "PolylineEmitter" | "SurfaceEmitter"
                | "VolumeEmitter") => {
                    p.position = c.field_or("position", Vec3::ZERO)?;
                    p.speed = c.field_or("speed", 0.0)?;
                    p.variation = c.field_or("variation", 0.25)?;
                    mass = c.field_or("mass", 0.0)?;
                    let d: Vec3 =
                        c.field_or("direction", if kind == "PolylineEmitter" { Vec3::Y } else { Vec3::ZERO })?;
                    let d = if kind == "ConeEmitter" { c.field_or("direction", Vec3::Y)? } else { d };
                    p.direction = d.normalize_or(Vec3::Y);
                    p.cos_cone = match kind {
                        "ConeEmitter" => c.field_or("angle", std::f32::consts::FRAC_PI_4)?.cos(),
                        "SurfaceEmitter" => 1.0,
                        "PointEmitter" | "PolylineEmitter" | "VolumeEmitter" if d != Vec3::ZERO => 1.0,
                        _ => -1.0,
                    };
                    p.emitter = match kind {
                        "PolylineEmitter" => {
                            let pts = self.points(c)?;
                            let mut segs = Vec::new();
                            for run in to_faces(&c.field_or("coordIndex", Vec::new())?) {
                                for w in run.windows(2) {
                                    if let (Some(a), Some(b)) = (pts.get(w[0] as usize), pts.get(w[1] as usize)) {
                                        segs.extend([*a, *b]);
                                    }
                                }
                            }
                            EmitterShape::Polyline(segs)
                        }
                        "VolumeEmitter" => {
                            if !c.field_or("internal", true)? {
                                self.scene.report.approximated("VolumeEmitter internal='false' (emits inside)");
                            }
                            let pts = self.points(c)?;
                            let mut tris = Vec::new();
                            for face in to_faces(&c.field_or("coordIndex", Vec::new())?) {
                                for k in 1..face.len().saturating_sub(1) {
                                    let get = |i: u32| pts.get(i as usize).copied();
                                    if let (Some(a), Some(b), Some(d)) = (get(face[0]), get(face[k]), get(face[k + 1]))
                                    {
                                        tris.extend([a, b, d]);
                                    }
                                }
                            }
                            EmitterShape::Volume(tris)
                        }
                        "SurfaceEmitter" => {
                            let mut tris = Vec::new();
                            for s in elements(c) {
                                let s = self.resolve(s)?;
                                if let Some(t) = self.triangles_of(s)? {
                                    tris.extend(t);
                                }
                            }
                            EmitterShape::Surface(tris)
                        }
                        _ => EmitterShape::Point,
                    };
                    let (EmitterShape::Polyline(v) | EmitterShape::Surface(v) | EmitterShape::Volume(v)) =
                        &mut p.emitter
                    else {
                        continue;
                    };
                    let per = if kind == "PolylineEmitter" { 2 } else { 3 };
                    if v.is_empty() {
                        self.scene.report.warn(format!("{}: no shape to emit from (emits at its position)", c.label()));
                        p.emitter = EmitterShape::Point;
                    } else if v.len() > ParticleSystem::MAX_EMITTER * per {
                        self.scene.report.approximated(&format!("{kind} past {} pieces", ParticleSystem::MAX_EMITTER));
                        v.truncate(ParticleSystem::MAX_EMITTER * per);
                    }
                }
                "Appearance" => appearance = Some(c),
                "ForcePhysicsModel" if c.field_or("enabled", true)? => {
                    force += c.field_or("force", Vec3::new(0.0, -9.8, 0.0))?;
                }
                "WindPhysicsModel" if c.field_or("enabled", true)? => {
                    let d: Vec3 = c.field_or("direction", Vec3::X)?;
                    p.wind = d.normalize_or_zero() * c.field_or("speed", 0.1f32)?;
                    p.drag = 0.5;
                }
                "BoundedPhysicsModel" if c.field_or("enabled", true)? => {
                    for b in elements(c) {
                        let b = self.resolve(b)?;
                        if let Some(t) = self.triangles_of(b)? {
                            p.bounds.extend(t);
                        }
                    }
                    if p.bounds.len() > ParticleSystem::MAX_BOUNDS * 3 {
                        self.scene.report.approximated(&format!(
                            "BoundedPhysicsModel past {} triangles",
                            ParticleSystem::MAX_BOUNDS
                        ));
                        p.bounds.truncate(ParticleSystem::MAX_BOUNDS * 3);
                    }
                }
                "ForcePhysicsModel" | "WindPhysicsModel" | "BoundedPhysicsModel" => {}
                "Color" | "ColorRGBA" => {
                    let keys: Vec<f32> = g.field_or("colorKey", Vec::new())?;
                    let colors: Vec<Vec3> = if c.has_tag_name("Color") {
                        c.field_or("color", Vec::new())?
                    } else {
                        let rgba: Vec<Vec4> = c.field_or("color", Vec::new())?;
                        rgba.into_iter().map(Vec4::truncate).collect()
                    };
                    p.ramp = keys.into_iter().zip(colors).take(8).collect();
                }
                "TextureCoordinate" => tex_coords = Some(c.field_or("point", Vec::new())?),
                other => self.scene.report.unsupported(other),
            }
        }
        p.acceleration = force / if mass > 0.0 { mass } else { 1.0 };
        // texCoordKey: four texture coordinates (one quad) per key; each becomes the rectangle they span.
        if let Some(tc) = tex_coords {
            let keys: Vec<f32> = g.field_or("texCoordKey", Vec::new())?;
            p.tex_ramp = keys
                .into_iter()
                .zip(tc.chunks_exact(4))
                .take(8)
                .map(|(k, q)| {
                    let (lo, hi) = q.iter().fold((Vec2::MAX, Vec2::MIN), |(lo, hi), t| (lo.min(*t), hi.max(*t)));
                    (k, Vec4::new(lo.x, lo.y, hi.x, hi.y))
                })
                .collect();
        }
        if let Some(a) = appearance {
            for m in elements(a) {
                let m = self.resolve(m)?;
                if matches!(m.tag_name().name(), "Material" | "UnlitMaterial") {
                    let lit = m.has_tag_name("Material");
                    p.color = m.field_or("emissiveColor", if lit { Vec3::ZERO } else { Vec3::ONE })?;
                    if lit && p.color == Vec3::ZERO {
                        p.color = m.field_or("diffuseColor", Vec3::splat(0.8))?;
                    }
                    p.alpha = 1.0 - m.field_or("transparency", 0.0f32)?;
                } else if is_texture(m.name()) && !crate::texture3d::TEXTURE3D_NODES.contains(&m.name()) {
                    p.texture = self.texture(m)?;
                }
            }
        }
        self.scene.particles.push(p);
        Ok(())
    }

    /// A geometry node's triangles (3 points each, in its own space), for emitters and bounds.
    fn triangles_of(&mut self, g: Node<'a, 'i>) -> Result<Option<Vec<Vec3>>> {
        let Some(mesh) = self.build_geometry(g)? else { return Ok(None) };
        if mesh.topology != Topology::Triangles {
            self.scene.report.ignored(&format!("{} as a particle emitter or bound (no surface)", g.name()));
            return Ok(None);
        }
        let v = |i: &u32| Vec3::from(mesh.vertices[*i as usize].position);
        Ok(Some(mesh.indices.iter().map(v).collect()))
    }

    fn lines(&mut self, g: Node<'a, 'i>) -> Result<Mesh> {
        let points = self.points(g)?;
        let lines: Vec<Vec<u32>> = if g.has_tag_name("IndexedLineSet") {
            to_faces(&g.field_or("coordIndex", Vec::new())?)
        } else {
            let counts: Vec<i32> = g.field_or("vertexCount", Vec::new())?;
            let mut start = 0u32;
            counts
                .iter()
                .map(|&c| {
                    let run = (start..start + c.max(0) as u32).collect();
                    start += c.max(0) as u32;
                    run
                })
                .collect()
        };
        let colors = self.colors(g)?.unwrap_or_default();
        let color_index: Vec<i32> = g.field_or("colorIndex", Vec::new())?;
        let colors = geometry::bind(&colors, g.field_or("colorPerVertex", true)?, &color_index, &lines, "color")
            .map_err(|e| g.invalid(e.to_string()))?;
        if let Some(&bad) = lines.iter().flatten().find(|&&c| c as usize >= points.len()) {
            return Err(g.invalid(format!("coordinate index {bad} is out of range ({} points)", points.len())));
        }
        Ok(geometry::polylines(&points, &lines, &colors))
    }

    // --- Appearance --------------------------------------------------------

    /// The material-table entry for an Appearance (shared by every Shape
    /// that USEs it, so one event recolours them all).
    fn material_id(&mut self, appearance: Option<Node<'a, 'i>>, mesh: &Mesh) -> Result<u32> {
        let key = (appearance.map(|a| a.id()), mesh.topology != Topology::Triangles);
        if let Some(&id) = self.material_ids.get(&key) {
            return Ok(id);
        }
        let material = self.material(appearance, mesh)?;
        let id = self.scene.materials.len() as u32;
        // A MovieTexture plays through this material's texture matrix.
        if let Some(movie) = appearance
            .and_then(|a| elements(a).find_map(|c| self.resolve(c).ok().filter(|c| c.has_tag_name("MovieTexture"))))
            .and_then(|m| self.movie_ids.get(&m.id()).map(|(i, _)| *i))
        {
            self.scene.movies[movie as usize].materials.push((id, material.texture_matrix));
        }
        self.scene.materials.push(material);
        self.material_ids.insert(key, id);
        if let Some(app) = appearance {
            const MATERIALS: &[&str] = &["Material", "UnlitMaterial", "PhysicalMaterial", "TwoSidedMaterial"];
            if let Some(m) = self.child(app, MATERIALS)? {
                self.used_as(m, id);
            }
            if let Some(mut t) =
                self.child(app, &["TextureTransform", "TextureTransform3D", "MultiTextureTransform"])?
            {
                if t.has_tag_name("MultiTextureTransform") {
                    if let Some(first) = elements(t).next() {
                        t = self.resolve(first)?;
                    }
                }
                if t.has_tag_name("TextureTransform") {
                    let fields = TextureTransform2D {
                        center: t.field_or("center", Vec2::ZERO)?,
                        rotation: t.field_or("rotation", 0.0)?,
                        scale: t.field_or("scale", Vec2::ONE)?,
                        translation: t.field_or("translation", Vec2::ZERO)?,
                    };
                    self.texture_transforms.entry(t.id()).or_insert_with(|| (Vec::new(), fields)).0.push(id);
                }
                if t.has_tag_name("TextureTransform3D") {
                    let fields = crate::runtime::TextureTransform3D {
                        center: t.field_or("center", Vec3::ZERO)?,
                        rotation: t.field_or("rotation", Quat::IDENTITY)?,
                        scale: t.field_or("scale", Vec3::ONE)?,
                        translation: t.field_or("translation", Vec3::ZERO)?,
                    };
                    self.texture_transforms_3d.entry(t.id()).or_insert_with(|| (Vec::new(), fields)).0.push(id);
                }
            }
        }
        Ok(id)
    }

    fn material(&mut self, appearance: Option<Node<'a, 'i>>, mesh: &Mesh) -> Result<Material> {
        let lines_or_points = mesh.topology != Topology::Triangles;
        let Some(app) = appearance else {
            return Ok(Material::UNLIT_WHITE);
        };

        let m = self.child(app, &["Material", "UnlitMaterial", "PhysicalMaterial", "TwoSidedMaterial"])?;
        let mut out = match m {
            None => Material::UNLIT_WHITE,
            Some(m) => self.material_node(m)?,
        };
        if let Some(m) = m {
            out.textures = self.material_textures(m)?;
        }
        if let Some(mode) = app.attribute("alphaMode") {
            match crate::scene::AlphaMode::parse(mode) {
                Some(m) => out.alpha_mode = m,
                None => self
                    .scene
                    .report
                    .warn(format!("Appearance alphaMode \"{mode}\" is not AUTO, OPAQUE, MASK or BLEND")),
            }
        }
        out.alpha_cutoff = app.field_or("alphaCutoff", 0.5f32)?.clamp(0.0, 1.0);

        // Appearance.texture: X3D's original texture slot, the diffuse (or emissive) texture of a material
        // that has none. Its colour is multiplied by the material's (19775-1 V4 17.2.2.3, 17.2.2.5).
        for c in elements(app) {
            let field = c.attribute("containerField").unwrap_or("texture");
            if is_texture(c.name())
                && field == "texture"
                && out.textures.base.is_none()
                && out.textures.reflection.is_none()
                && out.textures.volume.is_none()
            {
                let c = self.resolve(c)?;
                if is_cube_map(c.name()) {
                    out.textures.reflection = self.reflection(c)?;
                } else if crate::texture3d::TEXTURE3D_NODES.contains(&c.name()) {
                    out.textures.volume = self.volume_3d(c)?;
                } else if c.has_tag_name("MultiTexture") {
                    let (base, reflection, add, multi) = self.multi_texture(c)?;
                    (out.textures.base, out.textures.reflection, out.textures.reflect_add) = (base, reflection, add);
                    out.textures.multi = multi;
                } else {
                    out.textures.base = self.texture(c)?;
                }
            }
        }
        out.texture_matrix = self.texture_matrix(app)?;
        if let Some(multi) = &mut out.textures.multi {
            // Stage i moves by MultiTextureTransform's transform i (the last one past the end), or by the one
            // TextureTransform; the shader applies them per stage, so the shared matrix is the identity.
            let transforms: Vec<Mat4> = match self.child(app, &["MultiTextureTransform"])? {
                Some(t) => {
                    let mut v = Vec::new();
                    for c in elements(t) {
                        let c = self.resolve(c)?;
                        v.push(self.transform_node_matrix(c)?);
                    }
                    v
                }
                None => vec![out.texture_matrix],
            };
            let mut m = (*multi.0).clone();
            for (i, s) in m.stages.iter_mut().enumerate() {
                s.matrix = transforms.get(i).or(transforms.last()).copied().unwrap_or(Mat4::IDENTITY);
            }
            *multi = crate::scene::Multi(Arc::new(m));
            out.texture_matrix = Mat4::IDENTITY;
        }
        // X3D lists shaders in order of preference: take the first one in a language we run.
        let shaders: Vec<_> = elements(app)
            .filter_map(|c| self.resolve(c).ok())
            .filter(|c| matches!(c.name(), "ComposedShader" | "ProgramShader" | "PackagedShader"))
            .collect();
        let mut skipped = Vec::new();
        for c in &shaders {
            let language = c.attribute("language").unwrap_or("").trim().trim_matches('"').to_ascii_uppercase();
            let runs = match c.name() {
                "PackagedShader" => language == "WGSL",
                _ => matches!(language.as_str(), "" | "GLSL" | "WGSL"),
            };
            if runs {
                out.shader = self.composed_shader(*c)?;
                if out.shader.is_some() {
                    break;
                }
            } else {
                skipped.push(format!("{} language='{language}'", c.name()));
            }
        }
        if out.shader.is_none() {
            for s in skipped {
                self.scene.report.unsupported(&s);
            }
        }
        // FillProperties: polygons only (lines and points ignore it, as X3D says).
        if let Some(f) = self.child(app, &["FillProperties"])? {
            if !lines_or_points {
                let style = crate::scene::FillStyle {
                    filled: f.field_or("filled", true)?,
                    hatched: f.field_or("hatched", true)?,
                    hatch_color: f.field_or("hatchColor", Vec3::ONE)?,
                    hatch_style: f.field_or("hatchStyle", 1i32)?.clamp(0, 255) as u8,
                };
                if style.hatched && !(1..=6).contains(&style.hatch_style) {
                    self.scene.report.approximated(&format!(
                        "FillProperties hatchStyle {} (only the ISO 9973 styles 1 to 6; none drawn)",
                        style.hatch_style
                    ));
                }
                // The X3D defaults (filled, hatched with style 1) are worth keeping: they draw hatching.
                out.fill = Some(style);
            }
        }
        // Line width / point size (X3D: a multiple of the 1 px nominal size).
        if let Some(p) = self.child(app, &["LineProperties", "PointProperties"])? {
            let (field, applied) = match p.name() {
                "LineProperties" => ("linewidthScaleFactor", p.field_or("applied", true)?),
                _ => ("pointSizeScaleFactor", true),
            };
            if applied {
                out.line_width = p.field_or(field, 1.0f32)?.max(1.0);
            }
            if p.name() == "PointProperties" {
                out.point = Some(crate::scene::PointStyle {
                    scale: p.field_or("pointSizeScaleFactor", 1.0f32)?,
                    min: p.field_or("pointSizeMinValue", 1.0f32)?,
                    max: p.field_or("pointSizeMaxValue", 1.0f32)?,
                    attenuation: p.field_or("attenuation", Vec3::X)?,
                });
            }
        }

        if lines_or_points {
            // X3D: lines and points are unlit, drawn in emissiveColor.
            out.unlit = true;
        }
        Ok(out)
    }

    fn material_node(&mut self, m: Node<'a, 'i>) -> Result<Material> {
        let mut out = Material::default();
        match m.name() {
            "Material" | "TwoSidedMaterial" => {
                if m.has_tag_name("TwoSidedMaterial") {
                    let d = crate::scene::BackMaterial::default();
                    out.back = Some(crate::scene::BackMaterial {
                        separate: m.field_or("separateBackColor", false)?,
                        diffuse: m.field_or("backDiffuseColor", d.diffuse)?,
                        emissive: m.field_or("backEmissiveColor", d.emissive)?,
                        specular: m.field_or("backSpecularColor", d.specular)?,
                        shininess: m.field_or::<f32>("backShininess", d.shininess)?.clamp(0.0, 1.0),
                        ambient_intensity: m
                            .field_or::<f32>("backAmbientIntensity", d.ambient_intensity)?
                            .clamp(0.0, 1.0),
                        transparency: m.field_or::<f32>("backTransparency", d.transparency)?.clamp(0.0, 1.0),
                    });
                }
                out.diffuse = m.field_or("diffuseColor", out.diffuse)?;
                out.emissive = m.field_or("emissiveColor", out.emissive)?;
                out.specular = m.field_or("specularColor", out.specular)?;
                out.shininess = m.field_or("shininess", out.shininess)?;
                out.ambient_intensity = m.field_or("ambientIntensity", out.ambient_intensity)?;
                out.transparency = m.field_or("transparency", 0.0)?;
            }
            "UnlitMaterial" => {
                out.emissive = m.field_or("emissiveColor", Vec3::ONE)?;
                out.diffuse = out.emissive;
                out.transparency = m.field_or("transparency", 0.0)?;
                out.unlit = true;
            }
            _ => {
                // PhysicalMaterial: glTF-style metallic-roughness. X3D's defaults
                // are metallic = roughness = 1 (a rough metal).
                out.diffuse = m.field_or("baseColor", Vec3::ONE)?;
                out.emissive = m.field_or("emissiveColor", Vec3::ZERO)?;
                out.transparency = m.field_or("transparency", 0.0)?;
                let mut pbr = Pbr {
                    metallic: m.field_or("metallic", 1.0)?,
                    roughness: m.field_or("roughness", 1.0)?,
                    occlusion_strength: m.field_or("occlusionStrength", 1.0)?,
                    normal_scale: m.field_or("normalScale", 1.0)?,
                    ..Pbr::default()
                };
                out.emissive *= self.khr_materials(m, &mut pbr);
                out.pbr = Some(pbr);
            }
        }
        Ok(out)
    }

    /// glTF material extensions on a PhysicalMaterial (a project extension; X3D 4.0 has no fields for them).
    /// They ride in standard metadata, shaped like the glTF JSON: a `MetadataSet` named after the extension
    /// holding a `MetadataFloat` per property, anywhere in the material's metadata:
    ///
    /// ```xml
    /// <PhysicalMaterial baseColor='0.6 0 0' metallic='0' roughness='0.5'>
    ///   <MetadataSet containerField='metadata' name='KHR_materials_clearcoat'>
    ///     <MetadataFloat containerField='value' name='clearcoatFactor' value='1'/>
    ///   </MetadataSet>
    /// </PhysicalMaterial>
    /// ```
    ///
    /// Read: `KHR_materials_ior` (ior), `_specular` (specularFactor, specularColorFactor), `_clearcoat`
    /// (clearcoatFactor, clearcoatRoughnessFactor), `_sheen` (sheenColorFactor, sheenRoughnessFactor) and
    /// `_emissive_strength` (emissiveStrength, returned: it scales the emissive colour). Other extensions are
    /// reported unsupported.
    fn khr_materials(&mut self, m: Node<'a, 'i>, pbr: &mut Pbr) -> f32 {
        let mut emissive_strength = 1.0;
        let sets: Vec<_> = m
            .descendants()
            .filter(|d| d.has_tag_name("MetadataSet"))
            .filter_map(|d| Some((d, d.attribute("name")?.strip_prefix("KHR_materials_")?)))
            .collect();
        for (set, ext) in sets {
            let floats = |name: &str| -> Option<Vec<f32>> {
                let f =
                    set.children().find(|c| c.has_tag_name("MetadataFloat") && c.attribute("name") == Some(name))?;
                f.field_or::<Vec<f32>>("value", Vec::new()).ok().filter(|v| !v.is_empty())
            };
            let one = |name: &str| floats(name).map(|v| v[0]);
            let rgb = |name: &str| floats(name).filter(|v| v.len() >= 3).map(|v| Vec3::new(v[0], v[1], v[2]));
            match ext {
                "ior" => pbr.ior = one("ior").unwrap_or(1.5).max(1.0),
                "specular" => {
                    pbr.specular = one("specularFactor").unwrap_or(1.0).clamp(0.0, 1.0);
                    pbr.specular_color = rgb("specularColorFactor").unwrap_or(Vec3::ONE).max(Vec3::ZERO);
                }
                "clearcoat" => {
                    pbr.clearcoat = one("clearcoatFactor").unwrap_or(0.0).clamp(0.0, 1.0);
                    pbr.clearcoat_roughness = one("clearcoatRoughnessFactor").unwrap_or(0.0).clamp(0.0, 1.0);
                }
                "sheen" => {
                    pbr.sheen_color = rgb("sheenColorFactor").unwrap_or(Vec3::ZERO).clamp(Vec3::ZERO, Vec3::ONE);
                    pbr.sheen_roughness = one("sheenRoughnessFactor").unwrap_or(0.0).clamp(0.0, 1.0);
                }
                "emissive_strength" => emissive_strength = one("emissiveStrength").unwrap_or(1.0).max(0.0),
                other => self.scene.report.unsupported(&format!("PhysicalMaterial KHR_materials_{other}")),
            }
        }
        emissive_strength
    }

    /// X3D 4 puts textures *inside* the material, each named by its
    /// `containerField`. Note: we read `containerField` from the element as
    /// written — a `USE` element carries its own.
    fn material_textures(&mut self, m: Node<'a, 'i>) -> Result<Textures> {
        let mut t = Textures::default();
        let unlit = m.has_tag_name("UnlitMaterial");
        for c in elements(m) {
            if !is_texture(c.name()) {
                continue;
            }
            let field = c.attribute("containerField").unwrap_or_default();
            let slot = match field {
                "baseTexture" | "diffuseTexture" => &mut t.base,
                "emissiveTexture" if unlit => &mut t.base,
                "emissiveTexture" => &mut t.emissive,
                "normalTexture" => &mut t.normal,
                "metallicRoughnessTexture" => &mut t.metallic_roughness,
                "occlusionTexture" => &mut t.occlusion,
                other => {
                    self.scene.report.unsupported(&format!("{} {other}", m.name()));
                    continue;
                }
            };
            let resolved = self.resolve(c)?;
            *slot = self.texture(resolved)?;
        }
        Ok(t)
    }

    /// A ComposedShader (ShaderParts), ProgramShader (ShaderPrograms, each with fields of its own) or
    /// PackagedShader (one WGSL module) → an entry in `Scene::shaders` (once per node, so a USE'd shader
    /// shares its fields).
    fn composed_shader(&mut self, n: Node<'a, 'i>) -> Result<Option<u32>> {
        if let Some(&id) = self.shader_ids.get(&n.id()) {
            return Ok(Some(id));
        }
        let wgsl = n.attribute("language").is_some_and(|l| l.trim().trim_matches('"').eq_ignore_ascii_case("WGSL"));
        let mut vertex = None;
        let mut fragment = None;
        let mut fields = Vec::new();
        if n.has_tag_name("PackagedShader") {
            let module = self.shader_part_source(n)?;
            vertex.clone_from(&module);
            fragment = module;
        }
        let kind = if n.has_tag_name("ProgramShader") { "ShaderProgram" } else { "ShaderPart" };
        let parts: Vec<_> = elements(n).filter_map(|p| self.resolve(p).ok()).filter(|p| p.has_tag_name(kind)).collect();
        for part in parts {
            let source = self.shader_part_source(part)?;
            match part.attribute("type").unwrap_or("VERTEX").trim().trim_matches('"') {
                "VERTEX" => vertex = source,
                "FRAGMENT" => fragment = source,
                other => self.scene.report.unsupported(&format!("{kind} type='{other}'")),
            }
            // A ShaderProgram's own fields join the shader's; ROUTEs to the program reach them.
            if kind == "ShaderProgram" {
                let first = fields.len();
                self.shader_fields_of(part, &mut fields);
                self.program_fields.insert(part.id(), fields[first..].to_vec());
            }
        }
        let (Some(vertex), Some(fragment)) = (vertex, fragment) else {
            self.scene.report.warn(format!("{}: needs a VERTEX and a FRAGMENT part", n.label()));
            return Ok(None);
        };
        self.shader_fields_of(n, &mut fields);
        let id = self.scene.shaders.len() as u32;
        self.scene.shaders.push(ShaderSource { label: n.label(), wgsl, vertex, fragment, fields });
        self.shader_ids.insert(n.id(), id);
        Ok(Some(id))
    }

    /// `<field name='time' type='SFTime' value='0'/>` children: uniforms that events can set.
    fn shader_fields_of(&mut self, n: Node<'a, 'i>, fields: &mut Vec<(String, u32)>) {
        for f in elements(n).filter(|f| f.has_tag_name("field")) {
            let Some(name) = f.attribute("name") else { continue };
            let value = f.attribute("value").unwrap_or("");
            let parsed = match f.attribute("type").unwrap_or("SFFloat") {
                "SFFloat" => f32::parse_field(value).ok().map(Value::Float),
                "SFTime" | "SFDouble" => f64::parse_field(value).ok().map(Value::Time),
                "SFInt32" => i32::parse_field(value).ok().map(Value::Int),
                "SFBool" => bool::parse_field(value).ok().map(Value::Bool),
                "SFVec2f" => Vec2::parse_field(value).ok().map(Value::Vec2),
                "SFVec3f" | "SFColor" => Vec3::parse_field(value).ok().map(Value::Vec3),
                "SFVec4f" | "SFColorRGBA" => Vec4::parse_field(value).ok().map(Value::Vec4),
                "SFRotation" => Quat::parse_field(value).ok().map(Value::Rotation),
                other => {
                    self.scene.report.unsupported(&format!("ComposedShader field of type {other}"));
                    None
                }
            };
            // A field without a value starts at zero, like an unset uniform.
            fields.push((name.to_owned(), self.scene.shader_fields.len() as u32));
            self.scene.shader_fields.push(parsed.unwrap_or(Value::Float(0.0)));
        }
    }

    /// A ShaderPart's GLSL: inline text (CDATA), a `data:` url, or a file.
    fn shader_part_source(&mut self, part: Node<'a, 'i>) -> Result<Option<String>> {
        let strip_data = |s: &str| -> String {
            match s.trim_start().strip_prefix("data:") {
                Some(rest) => rest.split_once(',').map_or(rest, |(_, src)| src).to_owned(),
                None => s.to_owned(),
            }
        };
        // Inline text: X3D XML usually puts it in CDATA (roxmltree: text nodes).
        let text: String = part.children().filter_map(|c| c.text()).collect();
        if !text.trim().is_empty() {
            return Ok(Some(strip_data(&text)));
        }
        let urls: Vec<String> = part.field_or("url", Vec::new())?;
        if let Some(data) = urls.iter().find(|u| u.starts_with("data:")) {
            return Ok(Some(strip_data(data)));
        }
        if let Some(dir) = self.dir {
            if let Some(path) = urls.iter().map(|u| dir.join(u)).find(|p| p.is_file()) {
                return Ok(std::fs::read_to_string(&path).ok());
            }
        }
        self.scene.report.warn(format!("{}: no shader source among {urls:?}", part.label()));
        Ok(None)
    }

    /// An ImageTexture → a file on disk.
    fn texture(&mut self, el: Node<'a, 'i>) -> Result<Option<TextureRef>> {
        let mut t = self.texture_source(el)?;
        if let Some(t) = &mut t {
            self.texture_properties(el, t)?;
        }
        Ok(t)
    }

    /// A 2D texture's TextureProperties (19775-1 18.4.9): `boundaryModeS/T` replace repeatS/T and
    /// `magnificationFilter` picks sharp or smooth texels. The renderer always mipmaps with 16× anisotropic
    /// filtering, so `minificationFilter`, `generateMipMaps`, `anisotropicDegree`, `textureCompression` and
    /// `texturePriority` change nothing; a border (colour, width, CLAMP_TO_BOUNDARY) is approximated by the edge
    /// texel.
    fn texture_properties(&mut self, el: Node<'a, 'i>, t: &mut TextureRef) -> Result<()> {
        let Some(p) = self.child(el, &["TextureProperties"])? else { return Ok(()) };
        let [mirror_s, mirror_t] = &mut t.mirror;
        for (field, slot, mirror) in
            [("boundaryModeS", &mut t.repeat_s, mirror_s), ("boundaryModeT", &mut t.repeat_t, mirror_t)]
        {
            *mirror = p.attribute(field) == Some("MIRRORED_REPEAT");
            match p.attribute(field) {
                Some("REPEAT" | "MIRRORED_REPEAT") => *slot = true,
                Some("CLAMP" | "CLAMP_TO_EDGE") => *slot = false,
                Some("CLAMP_TO_BOUNDARY") => {
                    *slot = false;
                    self.scene
                        .report
                        .approximated("TextureProperties CLAMP_TO_BOUNDARY (the edge texel, not the border)");
                }
                _ => {}
            }
        }
        match p.attribute("magnificationFilter") {
            Some("NEAREST_PIXEL" | "FASTEST") => t.nearest = true,
            Some("AVG_PIXEL" | "NICEST") => t.nearest = false,
            _ => {}
        }
        if p.field_or("borderWidth", 0i32)? != 0 {
            self.scene.report.approximated("TextureProperties borderWidth (no texture borders)");
        }
        Ok(())
    }

    fn texture_source(&mut self, el: Node<'a, 'i>) -> Result<Option<TextureRef>> {
        if el.has_tag_name("PixelTexture") {
            return self.pixel_texture(el);
        }
        if el.has_tag_name("MultiTexture") {
            let (base, reflection, _, multi) = self.multi_texture(el)?;
            if reflection.is_some() {
                self.scene.report.ignored("MultiTexture cube map stage outside Appearance.texture");
            }
            // In a material's texture slot (one picture, one set of coordinates): the stages baked into one.
            if let Some(m) = multi {
                if m.0.stages.len() > 1 {
                    self.scene.report.approximated(
                        "MultiTexture in a material texture field (stages baked through one set of coordinates)",
                    );
                }
                let images: Vec<(image::RgbaImage, crate::multitex::Stage)> =
                    m.0.stages.iter().filter_map(|s| decode(&s.texture).map(|img| (img, s.stage))).collect();
                let refs: Vec<_> = images.iter().map(|(i, s)| (i, *s)).collect();
                return Ok(
                    crate::multitex::composite(&refs, m.0.factor).and_then(|img| inline_png(&img, "multi", true))
                );
            }
            return Ok(base);
        }
        if el.has_tag_name("MovieTexture") {
            return self.movie_texture(el);
        }
        if el.has_tag_name("RenderedTexture") {
            return self.rendered_texture(el);
        }
        if !el.has_tag_name("ImageTexture") {
            self.scene.report.unsupported(&format!("{} (only ImageTexture and PixelTexture so far)", el.name()));
            return Ok(None);
        }
        let urls: Vec<String> = el.field_or("url", Vec::new())?;
        self.texture_from_urls(el, &urls)
    }

    /// The first of `urls` that loads: a `data:` url, or a file next to the scene. `el` gives repeatS / repeatT.
    fn texture_from_urls(&mut self, el: Node<'a, 'i>, urls: &[String]) -> Result<Option<TextureRef>> {
        // 🦀 `data:` urls carry the image itself (base64), no folder needed.
        if let Some(bytes) = urls.iter().find_map(|u| data_url_bytes(u)) {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            bytes.hash(&mut h);
            return Ok(Some(TextureRef {
                path: PathBuf::from(format!("data:{:016x}", h.finish())),
                repeat_s: el.field_or("repeatS", true)?,
                repeat_t: el.field_or("repeatT", true)?,
                mirror: [false; 2],
                inline: Some(bytes.into()),
                nearest: false,
            }));
        }
        // A file the host handed over (`spz::provide`; the browser build fetches it before `load_scene`).
        let provided = || urls.iter().find_map(|u| crate::spz::provided(u).map(|b| (u, b)));
        let Some(dir) = self.dir else {
            if let Some((u, b)) = provided() {
                return Ok(Some(TextureRef {
                    path: PathBuf::from(format!("provided:{u}")),
                    repeat_s: el.field_or("repeatS", true)?,
                    repeat_t: el.field_or("repeatT", true)?,
                    mirror: [false; 2],
                    inline: Some((*b).clone().into()),
                    nearest: false,
                }));
            }
            self.scene.report.unsupported("ImageTexture (no folder: the scene was parsed from a string)");
            return Ok(None);
        };
        let found = urls
            .iter()
            .filter(|u| !u.contains("://") && !u.starts_with("data:"))
            .map(|u| dir.join(u))
            .find(|p| p.is_file());
        let Some(path) = found else {
            self.scene.report.warn(format!("{}: no texture file among {urls:?}", el.label()));
            return Ok(None);
        };
        Ok(Some(TextureRef {
            path: path.canonicalize().unwrap_or(path),
            repeat_s: el.field_or("repeatS", true)?,
            repeat_t: el.field_or("repeatT", true)?,
            mirror: [false; 2],
            inline: None,
            nearest: false,
        }))
    }

    /// RenderedTexture (X3D 4.1): a 2D picture of the scene from its `viewpoint`, drawn by the renderer
    /// (see [`crate::scene::RenderedTexture`]). Its camera and excluded draws are settled in `finish`.
    fn rendered_texture(&mut self, el: Node<'a, 'i>) -> Result<Option<TextureRef>> {
        if let Some(t) = self.rendered_ids.get(&el.id()) {
            return Ok(Some(t.clone()));
        }
        let dims: Vec<i32> = el.field_or("dimensions", vec![128, 128, 4, 1, 1])?;
        let side = |i: usize| {
            let n = dims.get(i).copied().unwrap_or(128);
            n.clamp(1, crate::scene::RenderedTexture::MAX_SIZE as i32) as u32
        };
        let (width, height) = (side(0), side(1));
        let update = crate::scene::CubeUpdate::parse(el.attribute("update").unwrap_or("NONE").trim_matches('"').trim());
        let depth: Vec<bool> = el.field_or("depthMap", Vec::new())?;
        if depth.iter().any(|&d| d) {
            self.scene.report.approximated("RenderedTexture depthMap (the colour picture is drawn)");
        }
        let mut camera = None;
        let mut exclude = Vec::new();
        for c in elements(el) {
            let field = c.attribute("containerField");
            let c = self.resolve(c)?;
            match field.unwrap_or(if c.name().ends_with("Viewpoint") { "viewpoint" } else { "" }) {
                "viewpoint" if camera.is_none() => camera = Some(c),
                "excludeNodes" => exclude.push(c.id()),
                "scene" => self.scene.report.approximated("RenderedTexture scene (the main scene is drawn)"),
                "background" | "fogs" | "foreground" | "navigationInfo" => self
                    .scene
                    .report
                    .approximated(&format!("RenderedTexture {} (the scene's own is used)", field.unwrap_or_default())),
                _ => {}
            }
        }
        // Where the camera stands until `finish` finds the Viewpoint in the scene: its own fields.
        let mut viewpoint = Viewpoint::default();
        if let Some(v) = camera {
            let d = Viewpoint::default();
            viewpoint.position = v.field_or("position", d.position)?;
            viewpoint.orientation = v.field_or("orientation", Quat::IDENTITY)?;
            if v.has_tag_name("OrthoViewpoint") {
                let f: Vec<f32> = v.field_or("fieldOfView", vec![-1.0, -1.0, 1.0, 1.0])?;
                let get = |i: usize, d: f32| f.get(i).copied().unwrap_or(d);
                viewpoint.ortho = Some([get(0, -1.0), get(1, -1.0), get(2, 1.0), get(3, 1.0)]);
            } else {
                viewpoint.field_of_view = v.field_or("fieldOfView", d.field_of_view)?;
            }
            viewpoint.def = v.attribute("DEF").unwrap_or_default().to_owned();
        }
        let id = NEXT_TARGET.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.rendered_pending.push((
            self.scene.rendered_textures.len(),
            camera.and_then(|v| v.attribute("DEF")),
            exclude,
        ));
        self.scene.rendered_textures.push(crate::scene::RenderedTexture {
            id,
            width,
            height,
            update,
            viewpoint,
            exclude: Vec::new(),
        });
        let t = TextureRef {
            path: crate::scene::RenderedTexture::path(id),
            repeat_s: el.field_or("repeatS", true)?,
            repeat_t: el.field_or("repeatT", true)?,
            mirror: [false; 2],
            inline: None,
            nearest: false,
        };
        self.rendered_ids.insert(el.id(), t.clone());
        Ok(Some(t))
    }

    /// MovieTexture: its frames decoded into an atlas, played by texture matrix ([`crate::movie`]).
    fn movie_texture(&mut self, el: Node<'a, 'i>) -> Result<Option<TextureRef>> {
        if let Some((_, t)) = self.movie_ids.get(&el.id()) {
            return Ok(Some(t.clone()));
        }
        let urls: Vec<String> = el.field_or("url", Vec::new())?;
        let bytes = urls.iter().find_map(|u| data_url_bytes(u)).or_else(|| {
            let dir = self.dir?;
            urls.iter()
                .filter(|u| !u.contains("://") && !u.starts_with("data:"))
                .map(|u| dir.join(u))
                .find_map(|p| std::fs::read(p).ok())
        });
        let Some(bytes) = bytes else {
            self.scene.report.warn(format!("{}: no movie file among {urls:?}", el.label()));
            return Ok(None);
        };
        let Some(atlas) = crate::movie::decode(&bytes) else {
            self.scene
                .report
                .approximated("MovieTexture video (only animated GIF and APNG are decoded; drawn untextured)");
            return Ok(None);
        };
        if atlas.dropped > 0 {
            self.scene.report.approximated("MovieTexture with more frames than fit one texture (some dropped)");
        }
        let repeat = el.field_or("repeatS", true)? || el.field_or("repeatT", true)?;
        let Some(texture) = inline_png(&atlas.image, "movie", repeat) else { return Ok(None) };
        let index = self.scene.movies.len() as u32;
        self.scene.movies.push(crate::movie::Movie {
            materials: Vec::new(),
            cols: atlas.cols,
            rows: atlas.rows,
            ends: atlas.ends,
            looping: el.field_or("loop", false)?,
            speed: f64::from(el.field_or("speed", 1.0f32)?),
            start: el.field_or("startTime", 0.0f64)?,
            stop: el.field_or("stopTime", 0.0f64)?,
            pause: el.field_or("pauseTime", 0.0f64)?,
            resume: el.field_or("resumeTime", 0.0f64)?,
            active: false,
            shown: None,
            announce: true,
        });
        self.movie_ids.insert(el.id(), (index, texture.clone()));
        Ok(Some(texture))
    }

    /// `PixelTexture`: `image="width height components pixel…"`, one integer per pixel (hex allowed):
    /// 1 = grey, 2 = grey + alpha, 3 = RGB, 4 = RGBA, the first byte the highest (19775-1 section 18.4.5, SFImage).
    /// The pixels run from the bottom-left of the picture, up. Drawn as sharp blocks, as X_ITE does.
    fn pixel_texture(&mut self, el: Node<'a, 'i>) -> Result<Option<TextureRef>> {
        let raw: String = el.attribute("image").unwrap_or("").to_owned();
        let toks: Vec<&str> =
            raw.split(|c: char| c.is_ascii_whitespace() || c == ',').filter(|t| !t.is_empty()).collect();
        let num = |t: &str| -> Option<u32> {
            match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                Some(h) => u32::from_str_radix(h, 16).ok(),
                None => t.parse::<u32>().ok(),
            }
        };
        let head: Vec<u32> = toks.iter().take(3).filter_map(|t| num(t)).collect();
        if head.len() < 3 || head[0] == 0 || head[1] == 0 || head[2] == 0 || head[2] > 4 {
            if !toks.is_empty() {
                self.scene
                    .report
                    .warn(format!("{}: PixelTexture image field is not 'width height components pixels…'", el.label()));
            }
            return Ok(None);
        }
        let (w, h, comps) = (head[0], head[1], head[2]);
        let px: Vec<u32> = toks[3..].iter().filter_map(|t| num(t)).collect();
        if (px.len() as u64) < u64::from(w) * u64::from(h) {
            self.scene.report.warn(format!(
                "{}: PixelTexture has {} of {} pixels",
                el.label(),
                px.len(),
                u64::from(w) * u64::from(h)
            ));
            return Ok(None);
        }
        let mut img = image::RgbaImage::new(w, h);
        for (i, v) in px.iter().take((w * h) as usize).enumerate() {
            let (x, y) = (i as u32 % w, i as u32 / w);
            let b = |k: u32| ((v >> (8 * k)) & 0xff) as u8;
            let rgba = match comps {
                1 => [b(0), b(0), b(0), 255],
                2 => [b(1), b(1), b(1), b(0)],
                3 => [b(2), b(1), b(0), 255],
                _ => [b(3), b(2), b(1), b(0)],
            };
            img.put_pixel(x, h - 1 - y, image::Rgba(rgba)); // SFImage rows start at the bottom of the picture; the file's first row is its top
        }
        let mut bytes = Vec::new();
        if img.write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png).is_err() {
            return Ok(None);
        }
        use std::hash::{Hash, Hasher};
        let mut hs = std::collections::hash_map::DefaultHasher::new();
        bytes.hash(&mut hs);
        Ok(Some(TextureRef {
            path: PathBuf::from(format!("pixel:{:016x}", hs.finish())),
            repeat_s: el.field_or("repeatS", true)?,
            repeat_t: el.field_or("repeatT", true)?,
            mirror: [false; 2],
            inline: Some(bytes.into()),
            nearest: true,
        }))
    }

    // --- 3D textures and volumes (texture3d.rs, volume.rs) -----------------------

    /// A 3D texture on a surface (Appearance.texture): the texture, shared by everything that shows it.
    fn volume_3d(&mut self, el: Node<'a, 'i>) -> Result<Option<crate::scene::Volume3D>> {
        let Some(i) = self.texture3d(el)? else { return Ok(None) };
        let shared = self
            .volumes_3d
            .entry(i)
            .or_insert_with(|| crate::scene::Volume3D(Arc::new(self.scene.textures_3d[i as usize].clone())));
        Ok(Some(shared.clone()))
    }

    /// A PixelTexture3D, ComposedTexture3D or ImageTexture3D → its index in `Scene::textures_3d`.
    /// DEF/USE return the same index. `None` (with a report line) when it can't be read.
    fn texture3d(&mut self, el: Node<'a, 'i>) -> Result<Option<u32>> {
        use crate::texture3d as t3;
        let el = self.resolve(el)?;
        if let Some(&i) = self.textures_3d.get(&el.id()) {
            return Ok(Some(i));
        }
        let made: std::result::Result<t3::Texture3D, String> = match el.name() {
            "PixelTexture3D" => {
                let raw = el.attribute("image").unwrap_or("");
                let ints: Vec<i64> = raw
                    .split(|c: char| c.is_ascii_whitespace() || c == ',')
                    .filter(|t| !t.is_empty())
                    .filter_map(|t| match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                        Some(h) => i64::from_str_radix(h, 16).ok(),
                        None => t.parse::<i64>().ok(),
                    })
                    .collect();
                t3::from_pixels(&ints)
            }
            "ComposedTexture3D" => {
                let mut slices = Vec::new();
                for c in elements(el) {
                    let c = self.resolve(c)?;
                    if c.name() == "TextureProperties" || !is_texture(c.name()) {
                        continue;
                    }
                    if let Some(img) = self.texture(c)?.as_ref().and_then(decode) {
                        slices.push(img);
                    }
                }
                t3::from_slices(&slices).map(|mut t| {
                    t.nearest = false;
                    t
                })
            }
            "ImageTexture3D" => {
                let urls: Vec<String> = el.field_or("url", Vec::new())?;
                self.image_texture3d(&urls)
            }
            other => Err(format!("{other} is not a 3D texture")),
        };
        let mut tex = match made {
            Ok(t) => t,
            Err(e) => {
                self.scene.report.warn(format!("{}: {e}", el.label()));
                return Ok(None);
            }
        };
        tex.label = el.label();
        tex.repeat = [el.field_or("repeatS", false)?, el.field_or("repeatT", false)?, el.field_or("repeatR", false)?];
        if let Some(p) = self.child(el, &["TextureProperties"])? {
            self.scene
                .report
                .approximated("TextureProperties on a 3D texture (boundary modes and magnificationFilter only)");
            for (k, f) in ["boundaryModeS", "boundaryModeT", "boundaryModeR"].iter().enumerate() {
                if let Some(mode) = p.attribute(*f) {
                    tex.repeat[k] = mode == "REPEAT";
                }
            }
            match p.attribute("magnificationFilter") {
                Some("NEAREST_PIXEL" | "FASTEST") => tex.nearest = true,
                Some(_) => tex.nearest = false,
                None => {}
            }
        }
        let i = self.scene.textures_3d.len() as u32;
        self.scene.textures_3d.push(tex);
        self.textures_3d.insert(el.id(), i);
        Ok(Some(i))
    }

    /// The first of `urls` that is an NRRD (a file next to the scene, or a `data:` url).
    fn image_texture3d(&mut self, urls: &[String]) -> std::result::Result<crate::texture3d::Texture3D, String> {
        let mut tried = Vec::new();
        for url in urls {
            // A `data:` url is named as such, not quoted whole.
            let u = if url.starts_with("data:") { "a data: url" } else { url.as_str() };
            let (bytes, dir) = if let Some(b) = data_url_bytes(url) {
                (b, self.dir.map(Path::to_path_buf))
            } else if u.contains("://") {
                tried.push(format!("{u} (not fetched)"));
                continue;
            } else if let Some(dir) = self.dir {
                let p = dir.join(u);
                match std::fs::read(&p) {
                    Ok(b) => (b, p.parent().map(Path::to_path_buf)),
                    Err(_) => {
                        tried.push(format!("{u} (no file)"));
                        continue;
                    }
                }
            } else {
                tried.push(format!("{u} (no folder)"));
                continue;
            };
            if crate::dds::is_dds(&bytes) {
                return crate::dds::from_dds(&bytes).map_err(|e| format!("{u}: {e}"));
            }
            if !bytes.starts_with(b"NRRD") {
                tried.push(format!("{u} (only NRRD and DDS are read, not DICOM)"));
                continue;
            }
            let (tex, notes) = crate::texture3d::from_nrrd(&bytes, dir.as_deref())?;
            if let Some((lo, hi)) = notes.rescaled {
                self.scene.report.approximated(&format!(
                    "ImageTexture3D values wider than 8 bits ({u}: {lo}..{hi} scaled to 0..255)"
                ));
            }
            return Ok(tex);
        }
        Err(format!("no readable volume among {tried:?}"))
    }

    /// VolumeData, SegmentedVolumeData or IsoSurfaceVolumeData → `Scene::volumes`.
    fn volume(&mut self, n: Node<'a, 'i>) -> Result<()> {
        use crate::volume::{Kind, MAX_OPS, MAX_RUNS, Volume};
        let field_of = |c: Node<'a, 'i>| -> String {
            c.attribute("containerField").map_or_else(|| default_container(c.name()).to_owned(), str::to_owned)
        };
        let (mut voxels, mut ids, mut styles) = (None, None, Vec::new());
        for c in elements(n) {
            let r = self.resolve(c)?;
            let field = field_of(c);
            if r.name().ends_with("VolumeStyle") {
                styles.push(r);
            } else if crate::texture3d::TEXTURE3D_NODES.contains(&r.name()) {
                match field.as_str() {
                    "segmentIdentifiers" => ids = self.texture3d(r)?,
                    "gradients" => self
                        .scene
                        .report
                        .approximated("IsoSurfaceVolumeData gradients (normals come from the voxels' own differences)"),
                    _ if voxels.is_none() => voxels = self.texture3d(r)?,
                    _ => self.scene.report.ignored(&format!("{} as a second voxels texture", r.name())),
                }
            } else {
                self.scene.report.unsupported(&format!("{} in {}", r.name(), n.name()));
            }
        }
        let Some(voxels) = voxels else {
            self.scene.report.warn(format!("{}: no voxels to draw", n.label()));
            return Ok(());
        };
        let mut ops = Vec::new();
        let mut runs = Vec::new();
        let mut transfer = None;
        let mut kind = match n.name() {
            "SegmentedVolumeData" => Kind::Segmented { ids, enabled: n.field_or("segmentEnabled", Vec::new())? },
            "IsoSurfaceVolumeData" => {
                let values: Vec<f32> = n.field_or("surfaceValues", Vec::new())?;
                let step = n.field_or("contourStepSize", 0.0f32)?;
                Kind::Iso {
                    values: crate::volume::iso_values(&values, step),
                    tolerance: n.field_or("surfaceTolerance", 0.0f32)?,
                }
            }
            _ => Kind::Plain,
        };
        if matches!(kind, Kind::Segmented { ids: None, .. }) {
            self.scene.report.warn(format!("{}: no segmentIdentifiers (every voxel is segment 0)", n.label()));
        }
        // VolumeData takes one style; the other two one per segment or surface.
        let one = matches!(kind, Kind::Plain);
        for (i, s) in styles.iter().enumerate() {
            if one && i > 0 {
                self.scene.report.ignored("VolumeData renderStyle after the first");
                break;
            }
            if s.name() == "ProjectionVolumeStyle" {
                if one {
                    if s.field_or("enabled", true)? {
                        let mode = match s.attribute("type").unwrap_or("MAX") {
                            "MIN" => crate::volume::Projection::Min,
                            "AVERAGE" => crate::volume::Projection::Average,
                            _ => crate::volume::Projection::Max,
                        };
                        kind = Kind::Projection { mode, threshold: s.field_or("intensityThreshold", 0.0f32)? };
                    }
                } else {
                    self.scene.report.ignored(&format!("ProjectionVolumeStyle in {}", n.name()));
                }
                continue;
            }
            if runs.len() == MAX_RUNS {
                self.scene.report.ignored(&format!("{} styles past the {MAX_RUNS}th", n.name()));
                break;
            }
            let first = ops.len() as u32;
            self.style_ops(*s, &mut ops, &mut transfer)?;
            runs.push((first, ops.len() as u32 - first));
        }
        if runs.is_empty() {
            runs.push((0, 0));
        }
        if ops.len() > MAX_OPS {
            self.scene.report.ignored(&format!("volume style steps past the {MAX_OPS}th"));
            ops.truncate(MAX_OPS);
            for r in &mut runs {
                r.0 = r.0.min(MAX_OPS as u32);
                r.1 = r.1.min(MAX_OPS as u32 - r.0);
            }
        }
        self.scene.volumes.push(Volume {
            node: self.node(),
            layer: self.layer,
            dimensions: n.field_or("dimensions", Vec3::ONE)?,
            voxels,
            kind,
            ops,
            runs,
            transfer,
            label: n.label(),
        });
        Ok(())
    }

    /// One render style → its ops (a ComposedVolumeStyle: its styles' ops, in order).
    fn style_ops(
        &mut self,
        s: Node<'a, 'i>,
        ops: &mut Vec<crate::volume::StyleOp>,
        transfer: &mut Option<TextureRef>,
    ) -> Result<()> {
        use crate::volume::{StyleOp, Weight};
        if !s.field_or("enabled", true)? {
            return Ok(());
        }
        if elements(s).any(|c| c.attribute("containerField") == Some("surfaceNormals")) {
            self.scene.report.approximated("volume style surfaceNormals (normals come from the voxels)");
        }
        let op = match s.name() {
            "OpacityMapVolumeStyle" => {
                let mut has = false;
                for c in elements(s) {
                    let c = self.resolve(c)?;
                    if crate::texture3d::TEXTURE3D_NODES.contains(&c.name()) {
                        self.scene.report.approximated("OpacityMapVolumeStyle 3D transfer function (not applied)");
                    } else if is_texture(c.name()) {
                        if let Some(t) = self.texture(c)? {
                            match transfer {
                                Some(old) if *old != t => self
                                    .scene
                                    .report
                                    .approximated("a second transfer function in one volume (the first is used)"),
                                _ => *transfer = Some(t),
                            }
                            has = true;
                        }
                    }
                }
                StyleOp::OpacityMap { transfer: has }
            }
            "BoundaryEnhancementVolumeStyle" => StyleOp::Boundary {
                retained: s.field_or("retainedOpacity", 0.2)?,
                boundary: s.field_or("boundaryOpacity", 0.9)?,
                factor: s.field_or("opacityFactor", 2.0)?,
            },
            "EdgeEnhancementVolumeStyle" => StyleOp::Edge {
                color: s.field_or("edgeColor", Vec4::new(0.0, 0.0, 0.0, 1.0))?,
                threshold: s.field_or("gradientThreshold", 0.4)?,
            },
            "SilhouetteEnhancementVolumeStyle" => StyleOp::Silhouette {
                retained: s.field_or("silhouetteRetainedOpacity", 1.0)?,
                boundary: s.field_or("silhouetteBoundaryOpacity", 0.0)?,
                sharpness: s.field_or("silhouetteSharpness", 0.5)?,
            },
            "ToneMappedVolumeStyle" => StyleOp::Tone {
                cool: s.field_or("coolColor", Vec4::new(0.0, 0.0, 1.0, 0.0))?,
                warm: s.field_or("warmColor", Vec4::new(1.0, 1.0, 0.0, 0.0))?,
            },
            "CartoonVolumeStyle" => StyleOp::Cartoon {
                orthogonal: s.field_or("orthogonalColor", Vec4::ONE)?,
                parallel: s.field_or("parallelColor", Vec4::new(0.0, 0.0, 0.0, 1.0))?,
                steps: s.field_or("colorSteps", 4)?.clamp(1, 64) as u32,
            },
            "ShadedVolumeStyle" => {
                if s.field_or("shadows", false)? {
                    self.scene.report.approximated("ShadedVolumeStyle shadows (not cast inside the volume)");
                }
                let m = self.child(s, &["Material", "TwoSidedMaterial", "UnlitMaterial", "PhysicalMaterial"])?;
                let get = |f: &str, d: Vec3| -> Result<Vec3> { m.map_or(Ok(d), |m| m.field_or(f, d)) };
                StyleOp::Shaded {
                    lighting: s.field_or("lighting", false)?,
                    diffuse: get("diffuseColor", Vec3::splat(0.8))?,
                    specular: get("specularColor", Vec3::ZERO)?,
                    emissive: get("emissiveColor", Vec3::ZERO)?,
                    shininess: m.map_or(Ok(0.2), |m| m.field_or("shininess", 0.2f32))?,
                    alpha: 1.0 - m.map_or(Ok(0.0), |m| m.field_or("transparency", 0.0f32))?,
                    material: m.is_some(),
                }
            }
            "ComposedVolumeStyle" => {
                for c in elements(s) {
                    let c = self.resolve(c)?;
                    if c.name() == "ProjectionVolumeStyle" {
                        self.scene.report.ignored("ProjectionVolumeStyle in a ComposedVolumeStyle");
                    } else if c.name().ends_with("VolumeStyle") {
                        self.style_ops(c, ops, transfer)?;
                    }
                }
                return Ok(());
            }
            "BlendedVolumeStyle" => {
                let mut voxels = None;
                for c in elements(s) {
                    let r = self.resolve(c)?;
                    if crate::texture3d::TEXTURE3D_NODES.contains(&r.name()) && voxels.is_none() {
                        voxels = self.texture3d(r)?;
                    } else if r.name().ends_with("VolumeStyle") {
                        self.scene
                            .report
                            .approximated("BlendedVolumeStyle renderStyle (the second volume is drawn plain)");
                    } else if is_texture(r.name()) {
                        self.scene
                            .report
                            .approximated("BlendedVolumeStyle weight transfer functions (TABLE uses the constant)");
                    }
                }
                let Some(voxels) = voxels else {
                    self.scene.report.warn(format!("{}: no voxels to blend", s.label()));
                    return Ok(());
                };
                let f = |k: &str| Weight::parse(s.attribute(k).unwrap_or("CONSTANT")).unwrap_or(Weight::Constant);
                StyleOp::Blended {
                    voxels,
                    weights: [s.field_or("weightConstant1", 0.5)?, s.field_or("weightConstant2", 0.5)?],
                    functions: [f("weightFunction1"), f("weightFunction2")],
                }
            }
            other => {
                self.scene.report.unsupported(other);
                return Ok(());
            }
        };
        ops.push(op);
        Ok(())
    }

    /// `ComposedCubeMapTexture` → six faces in GPU order (+X −X +Y −Y +Z −Z).
    /// X3D 4 field names (`frontTexture`…) and X3D 3 ones (`front`…) both work.
    fn cube_map(&mut self, el: Node<'a, 'i>) -> Result<Option<CubeMap>> {
        if el.has_tag_name("ImageCubeMapTexture") {
            return self.image_cube_map(el);
        }
        if !el.has_tag_name("ComposedCubeMapTexture") {
            self.scene.report.unsupported(&format!("{} (here only Composed and ImageCubeMapTexture)", el.name()));
            return Ok(None);
        }
        // X3D: front = −Z, back = +Z, left = −X, right = +X, top = +Y, bottom = −Y.
        let order = ["right", "left", "top", "bottom", "back", "front"];
        let mut faces = Vec::with_capacity(6);
        for face in order {
            let long = format!("{face}Texture");
            let child = el
                .children()
                .find(|c| c.is_element() && matches!(c.attribute("containerField"), Some(f) if f == face || f == long));
            let Some(child) = child else {
                self.scene.report.warn(format!("{}: no {long}", el.label()));
                return Ok(None);
            };
            let Some(t) = self.texture(child)? else { return Ok(None) };
            faces.push(t);
        }
        let Ok(faces) = <[TextureRef; 6]>::try_from(faces) else { return Ok(None) };
        Ok(Some(CubeMap { faces }))
    }

    /// An Anchor's links: `#name` (a Viewpoint here), an X3D file next to the scene (`other.x3d#name`), or
    /// anything else, for a web browser.
    fn anchor(&mut self, n: Node<'a, 'i>) -> Result<crate::scene::Anchor> {
        use crate::scene::Link;
        let urls: Vec<String> = n.field_or("url", Vec::new())?;
        let x3d = |p: &str| {
            let p = p.to_ascii_lowercase();
            [".x3d", ".x3dv", ".x3dz", ".wrl", ".wrz", ".gltf", ".glb"].iter().any(|e| p.ends_with(e))
        };
        let links = urls
            .iter()
            .filter_map(|u| {
                let u = u.trim();
                if let Some(name) = u.strip_prefix('#') {
                    return Some(Link::Viewpoint(name.to_owned()));
                }
                let (file, view) = u.split_once('#').map_or((u, None), |(f, v)| (f, Some(v.to_owned())));
                match self.dir {
                    Some(dir) if !u.contains("://") && x3d(file) => {
                        Some(Link::File { path: dir.join(file), viewpoint: view })
                    }
                    _ if u.is_empty() => None,
                    _ => Some(Link::Web(u.to_owned())),
                }
            })
            .collect();
        Ok(crate::scene::Anchor {
            description: n.attribute("description").unwrap_or_default().to_owned(),
            parameter: n.field_or("parameter", Vec::new())?,
            links,
        })
    }

    /// Whether a node with a `url` (a texture, an Inline, a sound…) finds one: a `data:` url, or a file next
    /// to the scene. What a LoadSensor watches; everything is read at load here, so this is its answer.
    fn url_loads(&self, el: Node<'a, 'i>) -> bool {
        let urls: Vec<String> = el.field_or("url", Vec::new()).unwrap_or_default();
        if el.has_tag_name("PixelTexture") {
            return true;
        }
        urls.iter().any(|u| {
            u.starts_with("data:")
                || crate::spz::provided(u).is_some()
                || self.dir.is_some_and(|d| !u.contains("://") && d.join(u.split('#').next().unwrap_or(u)).is_file())
        })
    }

    /// `ImageCubeMapTexture`: one picture (a cross, a strip or an equirectangular panorama) cut into six
    /// faces (see [`crate::cubemap`]).
    fn image_cube_map(&mut self, el: Node<'a, 'i>) -> Result<Option<CubeMap>> {
        let urls: Vec<String> = el.field_or("url", Vec::new())?;
        let Some(t) = self.texture_from_urls(el, &urls)? else { return Ok(None) };
        let Some(img) = decode(&t) else {
            self.scene.report.unsupported("ImageCubeMapTexture image that does not decode (DDS and KTX are not read)");
            return Ok(None);
        };
        let Some(faces) = crate::cubemap::split(&img) else {
            self.scene.report.unsupported(&format!(
                "ImageCubeMapTexture {}×{} (a cross, strip or 2:1 panorama is read)",
                img.width(),
                img.height()
            ));
            return Ok(None);
        };
        let names = ["right", "left", "top", "bottom", "back", "front"];
        let mut out = Vec::with_capacity(6);
        for (face, name) in faces.iter().zip(names) {
            match inline_png(face, &format!("cube-{name}"), false) {
                Some(r) => out.push(r),
                None => return Ok(None),
            }
        }
        let Ok(faces) = <[TextureRef; 6]>::try_from(out) else { return Ok(None) };
        Ok(Some(CubeMap { faces }))
    }

    /// A cube map texture on a surface: what it reflects.
    fn reflection(&mut self, el: Node<'a, 'i>) -> Result<Option<crate::scene::Reflection>> {
        use crate::scene::Reflection;
        if el.has_tag_name("GeneratedCubeMapTexture") {
            // 🦀 One counter for the whole process: Inlined files are parsed by their own parsers,
            // and their cubes must not be mistaken for ours.
            let id = *self
                .generated_cubes
                .entry(el.id())
                .or_insert_with(|| NEXT_TARGET.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
            let size: i32 = el.field_or("size", 128)?;
            let size = (size.clamp(8, 1024) as u32).next_power_of_two().min(1024);
            let update =
                crate::scene::CubeUpdate::parse(el.attribute("update").unwrap_or("NONE").trim_matches('"').trim());
            return Ok(Some(Reflection::Generated(crate::scene::GeneratedCube { id, size, update })));
        }
        Ok(self.cube_map(el)?.map(|c| Reflection::Faces(Box::new(c))))
    }

    /// `MultiTexture`: its 2D stages blended into one image (see [`crate::multitex`]), and a cube map
    /// stage, if any, as a reflection (added when its mode adds).
    #[allow(clippy::type_complexity)]
    fn multi_texture(
        &mut self,
        el: Node<'a, 'i>,
    ) -> Result<(Option<TextureRef>, Option<crate::scene::Reflection>, bool, Option<crate::scene::Multi>)> {
        use crate::multitex::Stage;
        let modes: Vec<String> = el.field_or("mode", Vec::new())?;
        let sources: Vec<String> = el.field_or("source", Vec::new())?;
        let functions: Vec<String> = el.field_or("function", Vec::new())?;
        let factor = el.field_or("color", Vec3::ONE)?.extend(el.field_or("alpha", 1.0f32)?);
        let mut flat: Vec<(TextureRef, Stage)> = Vec::new();
        let (mut reflection, mut add) = (None, false);
        let kids: Vec<_> = elements(el).filter(|c| is_texture(c.name())).collect();
        for (i, c) in kids.into_iter().enumerate() {
            let c = self.resolve(c)?;
            let Some(stage) = Stage::of(&modes, &sources, &functions, i) else {
                let mode = modes.get(i).cloned().unwrap_or_default();
                self.scene.report.unsupported(&format!("MultiTexture mode {mode}"));
                continue;
            };
            if is_cube_map(c.name()) {
                if reflection.is_none() {
                    reflection = self.reflection(c)?;
                    add = stage.rgb.adds();
                }
                continue;
            }
            if let Some(t) = self.texture(c)? {
                flat.push((t, stage));
            }
        }
        let plain = |s: &Stage| {
            use crate::multitex::Mode;
            matches!(s.rgb, Mode::Modulate | Mode::Replace)
                && s.rgb == s.alpha
                && !s.factor_source
                && !s.complement
                && !s.alpha_replicate
        };
        // One ordinary stage: the texture itself, as an ImageTexture would be.
        if flat.len() <= 1 && flat.first().is_none_or(|(_, s)| plain(s) && !s.diffuse_source && !s.specular_source) {
            return Ok((flat.pop().map(|(t, _)| t), reflection, add, None));
        }
        if flat.len() > crate::scene::MAX_STAGES {
            self.scene.report.approximated(&format!(
                "MultiTexture with {} stages (the first {} are drawn)",
                flat.len(),
                crate::scene::MAX_STAGES
            ));
            flat.truncate(crate::scene::MAX_STAGES);
        }
        // The shader combines the stages per pixel; their transforms are filled in by `material`.
        let stages = flat
            .into_iter()
            .map(|(texture, stage)| crate::scene::MultiStage { texture, stage, matrix: Mat4::IDENTITY })
            .collect();
        let multi = crate::scene::Multi(Arc::new(crate::scene::MultiTextures { stages, factor }));
        Ok((None, reflection, add, Some(multi)))
    }

    /// X3D 4.1 `EnvironmentLight`: the first one that is on lights the scene.
    fn environment_light(&mut self, n: Node<'a, 'i>) -> Result<()> {
        let field = |name: &str| n.children().find(|c| c.is_element() && c.attribute("containerField") == Some(name));
        let diffuse = match field("diffuseTexture") {
            Some(c) => self.cube_map(c)?,
            None => None,
        };
        let specular = match field("specularTexture") {
            Some(c) => self.cube_map(c)?,
            None => None,
        };
        let env = Environment {
            color: n.field_or("color", Vec3::ONE)?,
            intensity: n.field_or("intensity", 1.0)?,
            on: n.field_or("on", true)?,
            rotation: n.field_or("rotation", glam::Quat::IDENTITY)?,
            diffuse,
            specular,
        };
        if n.attribute("diffuseCoefficients").is_some() {
            self.scene.report.approximated("EnvironmentLight diffuseCoefficients (ignored; the cube maps are used)");
        }
        if env.diffuse.is_none() && env.specular.is_none() {
            self.scene.report.unsupported("EnvironmentLight without a ComposedCubeMapTexture");
        } else if self.scene.environment.is_none() && env.on {
            self.scene.environment = Some(env);
        }
        Ok(())
    }

    /// TextureTransform (2D), TextureTransform3D or TextureTransformMatrix3D.
    fn texture_matrix(&mut self, app: Node<'a, 'i>) -> Result<Mat4> {
        const KINDS: &[&str] =
            &["TextureTransform", "TextureTransform3D", "TextureTransformMatrix3D", "MultiTextureTransform"];
        let Some(mut t) = self.child(app, KINDS)? else {
            return Ok(Mat4::IDENTITY);
        };
        if t.has_tag_name("MultiTextureTransform") {
            // Under a MultiTexture each stage takes its own (see `material`); a single texture, the first.
            match elements(t).next() {
                Some(first) => t = self.resolve(first)?,
                None => return Ok(Mat4::IDENTITY),
            }
        }
        self.transform_node_matrix(t)
    }

    /// One TextureTransform, TextureTransform3D or TextureTransformMatrix3D as a matrix.
    fn transform_node_matrix(&mut self, t: Node<'a, 'i>) -> Result<Mat4> {
        // X3D: Tc' = −C × S × R × C × T × Tc (read right to left: translate,
        // move the centre to the origin, rotate, scale, move back).
        let compose = |c: Vec3, s: Vec3, r: Quat, t: Vec3| {
            Mat4::from_translation(-c)
                * Mat4::from_scale(s)
                * Mat4::from_quat(r)
                * Mat4::from_translation(c)
                * Mat4::from_translation(t)
        };
        Ok(match t.name() {
            "TextureTransform" => {
                let c: Vec2 = t.field_or("center", Vec2::ZERO)?;
                let s: Vec2 = t.field_or("scale", Vec2::ONE)?;
                let tr: Vec2 = t.field_or("translation", Vec2::ZERO)?;
                let r = Quat::from_rotation_z(t.field_or("rotation", 0.0)?);
                compose(c.extend(0.0), s.extend(1.0), r, tr.extend(0.0))
            }
            "TextureTransform3D" => compose(
                t.field_or("center", Vec3::ZERO)?,
                t.field_or("scale", Vec3::ONE)?,
                t.field_or("rotation", Quat::IDENTITY)?,
                t.field_or("translation", Vec3::ZERO)?,
            ),
            "TextureTransformMatrix3D" => {
                let m: Vec<f32> = t.field_or("matrix", Mat4::IDENTITY.to_cols_array().to_vec())?;
                match <[f32; 16]>::try_from(m) {
                    // SFMatrix4f is column-major: the translation is in the last four.
                    Ok(cols) => Mat4::from_cols_array(&cols),
                    Err(m) => {
                        return Err(t.invalid(format!("matrix has {} numbers, not 16", m.len())));
                    }
                }
            }
            _ => Mat4::IDENTITY,
        })
    }

    // --- Inline ------------------------------------------------------------

    /// Load another X3D file and place its contents here.
    fn inline(&mut self, n: Node<'a, 'i>, world: Mat4) -> Result<()> {
        let load = n.field_or("load", true)? || self.opts.load_all_inlines;
        let urls: Vec<String> = n.field_or("url", Vec::new())?;
        // The child file is in metres at its root (its own UNIT applied there); this one's root
        // scale is undone for it, so an Inline in millimetres under one in metres is not shrunk twice.
        let unscale = Mat4::from_scale(Vec3::splat(1.0 / self.length_unit));
        // A slot, loaded or not: `load` and `url` can change while the scene runs (crate::inline).
        let slot = self.scene.inlines.len();
        self.scene.inlines.push(crate::inline::Slot {
            urls: urls.clone(),
            dir: self.dir.map(Path::to_owned),
            load,
            state: crate::inline::LoadState::Idle,
            copy: None,
            parent: self.node(),
            place: world * unscale,
            scopes: self.scopes.clone(),
            clips: self.clips.clone(),
            anchor: self.anchors.last().copied(),
            layer: self.layer,
            sensors: self.nearest_sensors(),
        });
        self.inline_slots.entry(n.id()).or_default().push(slot as u32);
        if !load {
            self.scene.report.ignored("Inline load='false' (--load-all-inlines loads it)");
            return Ok(());
        }
        self.scene.inlines[slot].state = crate::inline::LoadState::Failed;
        if self.dir.is_none() && !urls.iter().any(|u| crate::spz::provided(u).is_some()) {
            self.scene.report.unsupported("Inline (no folder: the scene was parsed from a string)");
            return Ok(());
        }
        let Some((child, name)) = self.load_child(n, &urls)? else { return Ok(()) };
        let first = self.scene.nodes.len();
        self.scene.splice_slot(slot, &child, &name);
        self.scene.inlines[slot].state = crate::inline::LoadState::Ok;
        if self.length_unit != 1.0 {
            if let Some(r) = self.scene.nodes.get_mut(first) {
                r.local = crate::runtime::Local::Fixed(unscale * r.local_matrix());
            }
        }
        Ok(())
    }

    /// The scene in the first of `urls` that is a file next to this one (cached; a cycle is refused).
    fn load_child(&mut self, n: Node<'a, 'i>, urls: &[String]) -> Result<Option<(Arc<Scene>, String)>> {
        let Some(dir) = self.dir else {
            return self.load_provided_child(n, urls);
        };
        let found = urls.iter().filter(|u| !u.contains("://")).find_map(|u| {
            let p = dir.join(u);
            p.is_file().then(|| (u.clone(), p))
        });
        let Some((found_url, path)) = found else {
            self.scene.report.warn(format!("{}: no file among {urls:?}", n.label()));
            return Ok(None);
        };
        let path = path.canonicalize().unwrap_or(path);
        // A binary glTF mesh file inlines as its triangles (see `glb_child`).
        if is_gltf(&path) {
            return match std::fs::read(&path) {
                Ok(bytes) => self.glb_child(&found_url, &bytes, &path),
                Err(e) => {
                    self.scene.report.warn(format!("{}: {e}", path.display()));
                    Ok(None)
                }
            };
        }
        let name = path.file_name().map_or_else(|| path.display().to_string(), |f| f.to_string_lossy().into_owned());
        if self.inline.stack.contains(&path) {
            self.scene.report.warn(format!("{name}: Inline cycle; not loaded again"));
            return Ok(None);
        }
        let child = match self.inline.cache.get(&path) {
            Some(scene) => Arc::clone(scene),
            None => {
                self.inline.stack.push(path.clone());
                // 🦀 `self.inline` is `&mut InlineState`; passing it on lends it to
                // the nested load until that call returns.
                let loaded = load_file(&path, self.opts, self.inline);
                self.inline.stack.pop();
                match loaded {
                    Ok(scene) => {
                        let scene = Arc::new(scene);
                        self.inline.cache.insert(path, Arc::clone(&scene));
                        scene
                    }
                    Err(e) if !self.opts.strict => {
                        self.scene.report.warn(format!("{name}: {e}"));
                        return Ok(None);
                    }
                    Err(e) => return Err(e),
                }
            }
        };
        Ok(Some((child, name)))
    }

    /// A child file of a scene that came from no folder: one the host handed over by name
    /// ([`crate::spz::provide`], as the browser build does).
    fn load_provided_child(&mut self, n: Node<'a, 'i>, urls: &[String]) -> Result<Option<(Arc<Scene>, String)>> {
        let Some((url, bytes)) = urls.iter().find_map(|u| crate::spz::provided(u).map(|b| (u, b))) else {
            self.scene.report.unsupported(&format!("{} url (no folder: the scene was parsed from a string)", n.name()));
            return Ok(None);
        };
        // A handed-over GLB mesh file inlines as its triangles, as one next to the scene does.
        let named = url.split('#').next().unwrap_or(url);
        if bytes.starts_with(b"glTF") || is_gltf(Path::new(named)) {
            return self.glb_child(url, &bytes, &PathBuf::from(url));
        }
        let key = PathBuf::from(url);
        if let Some(scene) = self.inline.cache.get(&key) {
            return Ok(Some((Arc::clone(scene), url.clone())));
        }
        if self.inline.stack.contains(&key) {
            self.scene.report.warn(format!("{url}: Inline cycle; not loaded again"));
            return Ok(None);
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            self.scene.report.warn(format!("{url}: not UTF-8 text"));
            return Ok(None);
        };
        self.inline.stack.push(key.clone());
        let loaded = parse_inner(text, self.opts, None, self.inline);
        self.inline.stack.pop();
        match loaded {
            Ok(scene) => {
                let scene = Arc::new(scene);
                self.inline.cache.insert(key, Arc::clone(&scene));
                Ok(Some((scene, url.clone())))
            }
            Err(e) if !self.opts.strict => {
                self.scene.report.warn(format!("{url}: {e}"));
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    /// A `.glb` mesh file as a child scene (cached under `key`, like a text child): its triangles under the
    /// Inline's placement, with its materials, embedded images and vertex colours.
    fn glb_child(&mut self, url: &str, bytes: &[u8], key: &Path) -> Result<Option<(Arc<Scene>, String)>> {
        if let Some(scene) = self.inline.cache.get(key) {
            return Ok(Some((Arc::clone(scene), url.to_owned())));
        }
        if self.inline.stack.iter().any(|p| p.as_os_str() == key.as_os_str()) {
            self.scene.report.warn(format!("{url}: Inline cycle; not loaded again"));
            return Ok(None);
        }
        self.inline.stack.push(key.to_path_buf());
        let loaded = glb_child_scene(&key.to_string_lossy(), bytes, self.opts, self.inline);
        self.inline.stack.pop();
        match loaded {
            Ok(scene) => {
                let scene = Arc::new(scene);
                self.inline.cache.insert(key.to_path_buf(), Arc::clone(&scene));
                Ok(Some((scene, url.to_owned())))
            }
            Err(e) if !self.opts.strict => {
                self.scene.report.warn(format!("{url}: {e}"));
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    // --- Environment -------------------------------------------------------

    fn light(&mut self, n: Node<'a, 'i>, world: Mat4) -> Result<()> {
        let on = n.field_or("on", true)?;
        let color = n.field_or("color", Vec3::ONE)?;
        let intensity = n.field_or("intensity", 1.0)?;
        let ambient_intensity = n.field_or("ambientIntensity", 0.0)?;
        // Kept in the light's own space (events change these fields);
        // `kind` is the same light placed in the world.
        let local = match n.name() {
            "DirectionalLight" => LightKind::Directional { direction: n.field_or("direction", Vec3::NEG_Z)? },
            "PointLight" => LightKind::Point {
                location: n.field_or("location", Vec3::ZERO)?,
                attenuation: n.field_or("attenuation", Vec3::X)?,
                radius: n.field_or("radius", 100.0)?,
            },
            _ => LightKind::Spot {
                location: n.field_or("location", Vec3::ZERO)?,
                direction: n.field_or("direction", Vec3::NEG_Z)?,
                attenuation: n.field_or("attenuation", Vec3::X)?,
                radius: n.field_or("radius", 100.0)?,
                beam_width: n.field_or("beamWidth", std::f32::consts::FRAC_PI_4)?,
                cut_off_angle: n.field_or("cutOffAngle", std::f32::consts::FRAC_PI_2)?,
            },
        };
        // X3D: DirectionalLights default to lighting only their own group
        // (global='false'); point and spot lights default to global.
        let global = n.field_or("global", !n.has_tag_name("DirectionalLight"))?;
        let scope = if global { None } else { self.scopes.last().copied() };
        let id = self.scene.lights.len() as u32;
        self.scene.lights.push(Light {
            kind: local.transformed(&world),
            local,
            color,
            intensity,
            ambient_intensity,
            scope,
            on,
            shadows: n.field_or("shadows", false)?,
            shadow_intensity: n.field_or("shadowIntensity", 1.0f32)?.clamp(0.0, 1.0),
            node: self.node(),
            layer: self.layer,
        });
        self.used_as(n, id);
        Ok(())
    }

    /// TextureProjector / TextureProjectorParallel (see [`crate::projector`]).
    fn projector(&mut self, n: Node<'a, 'i>) -> Result<()> {
        use crate::projector::{Projector, Volume};
        let d = Projector::default();
        let volume = if n.has_tag_name("TextureProjectorParallel") {
            Volume::Parallel { rect: n.field_or("fieldOfView", glam::Vec4::new(-1.0, -1.0, 1.0, 1.0))? }
        } else {
            Volume::Perspective { field_of_view: n.field_or("fieldOfView", std::f32::consts::FRAC_PI_4)? }
        };
        let mut texture = None;
        for c in elements(n) {
            if c.attribute("containerField").unwrap_or("texture") == "texture" && is_texture(c.name()) {
                let c = self.resolve(c)?;
                if is_cube_map(c.name()) {
                    self.scene.report.ignored(&format!("{} as a projector's texture (a 2D one is needed)", c.name()));
                } else {
                    texture = self.texture(c)?;
                }
                break;
            }
        }
        if texture.is_none() {
            self.scene.report.warn(format!("{}: no texture to project", n.label()));
        }
        let global = n.field_or("global", true)?;
        // TextureProjectorParallel spells it `shadowsIntensity` in 19775-1 v4.0; read either.
        let shadow_intensity = match n.attribute("shadowsIntensity") {
            Some(_) => n.field_or("shadowsIntensity", 1.0f32)?,
            None => n.field_or("shadowIntensity", 1.0f32)?,
        };
        self.scene.projectors.push(Projector {
            volume,
            location: n.field_or("location", d.location)?,
            direction: n.field_or("direction", d.direction)?,
            up: n.field_or("upVector", d.up)?,
            near: n.field_or("nearDistance", d.near)?,
            far: n.field_or("farDistance", d.far)?,
            color: n.field_or("color", d.color)?,
            intensity: n.field_or("intensity", d.intensity)?,
            ambient_intensity: n.field_or("ambientIntensity", d.ambient_intensity)?,
            on: n.field_or("on", true)?,
            scope: if global { None } else { self.scopes.last().copied() },
            shadows: n.field_or("shadows", false)?,
            shadow_intensity: shadow_intensity.clamp(0.0, 1.0),
            texture,
            node: self.node(),
            layer: self.layer,
        });
        Ok(())
    }

    fn viewpoint(&mut self, n: Node<'a, 'i>, world: Mat4) -> Result<()> {
        if self.layer != 0 {
            return self.layer_viewpoint(n, world);
        }
        // OrthoViewpoint: `fieldOfView` is a box, not an angle.
        let ortho = if n.has_tag_name("OrthoViewpoint") {
            let f: Vec<f32> = n.field_or("fieldOfView", vec![-1.0, -1.0, 1.0, 1.0])?;
            let get = |i: usize, d: f32| f.get(i).copied().unwrap_or(d);
            Some([get(0, -1.0), get(1, -1.0), get(2, 1.0), get(3, 1.0)])
        } else {
            None
        };
        let d = Viewpoint::default();
        let (_, rotation, _) = world.to_scale_rotation_translation();
        let index = self.scene.viewpoints.len() as u32;
        self.used_as(n, index);
        let own = n.attribute("description").unwrap_or_default();
        let description = self
            .viewpoint_groups
            .iter()
            .map(|(d, _)| d.as_str())
            .filter(|d| !d.is_empty())
            .chain([own].into_iter().filter(|d| !d.is_empty()))
            .collect::<Vec<_>>()
            .join(" › ");
        self.scene.viewpoints.push(Viewpoint {
            description,
            def: n.attribute("DEF").unwrap_or_default().to_owned(),
            displayed: self.viewpoint_groups.iter().all(|(_, shown)| *shown),
            position: world.transform_point3(n.field_or("position", d.position)?),
            orientation: rotation * n.field_or("orientation", Quat::IDENTITY)?,
            field_of_view: if ortho.is_some() { d.field_of_view } else { n.field_or("fieldOfView", d.field_of_view)? },
            ortho,
            center_of_rotation: world.transform_point3(n.field_or("centerOfRotation", Vec3::ZERO)?),
            jump: n.field_or("jump", true)?,
        });
        Ok(())
    }

    /// X3D LayerSet: its layers get numbers from 1 (in `layers` order); `order` says which are drawn.
    fn layer_set(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        if std::mem::replace(&mut self.seen_layer_set, true) || self.layer != 0 {
            self.scene.report.approximated("a second LayerSet (only the first is used)");
            return Ok(());
        }
        if self.scene.layers.is_empty() {
            self.scene.layers.push(crate::layering::Layer::default());
        }
        let first = self.scene.layers.len() as u32;
        for c in elements(n) {
            let c = self.resolve(c)?;
            if !matches!(c.name(), "Layer" | "LayoutLayer") {
                continue;
            }
            let layer = crate::layering::Layer {
                def: c.attribute("DEF").unwrap_or_default().to_owned(),
                camera: if c.has_tag_name("LayoutLayer") {
                    crate::layering::LayerCamera::LAYOUT
                } else {
                    crate::layering::LayerCamera::Main
                },
                pickable: c.field_or("pickable", true)?,
                ..Default::default()
            };
            self.layer = self.scene.layers.len() as u32;
            self.scene.layers.push(layer);
            let result = self.layer_contents(c, world, depth + 1).and_then(|()| self.layer_backdrop());
            self.layer = 0;
            result?;
        }
        let order: Vec<i32> = n.field_or("order", vec![0])?;
        let count = self.scene.layers.len() as i32;
        self.scene.layer_order =
            order.into_iter().filter(|&i| i == 0 || (i >= first as i32 && i < count)).map(|i| i as u32).collect();
        Ok(())
    }

    /// A Background in a Layer: its first sky colour, drawn flat behind the layer ([`Self::layer_backdrop`]).
    fn layer_background(&mut self, n: Node<'a, 'i>) -> Result<()> {
        let l = self.layer as usize;
        if self.scene.layers[l].background.is_some() {
            return Ok(());
        }
        let sky: Vec<Vec3> = n.field_or("skyColor", vec![Vec3::ZERO])?;
        let transparency: f32 = n.field_or("transparency", 0.0)?;
        let pictures = elements(n).next().is_some()
            || ["frontUrl", "backUrl", "leftUrl", "rightUrl", "topUrl", "bottomUrl"]
                .iter()
                .any(|u| n.attribute(*u).is_some());
        if sky.len() > 1 || pictures || n.attribute("groundColor").is_some() {
            self.scene.report.approximated("Background in a Layer (its first sky colour, flat)");
        }
        let c = sky.first().copied().unwrap_or(Vec3::ZERO);
        self.scene.layers[l].background = Some(c.extend(1.0 - transparency.clamp(0.0, 1.0)));
        Ok(())
    }

    /// The layer's Background as an unlit square far down its camera's view, filling its viewport.
    fn layer_backdrop(&mut self) -> Result<()> {
        let layer = self.scene.layers[self.layer as usize].clone();
        let Some(color) = layer.background.filter(|c| c.w > 0.0) else { return Ok(()) };
        let Some((m, side)) = layer.backdrop() else {
            self.scene.report.approximated("Background in a Layer without a camera of its own (not drawn)");
            return Ok(());
        };
        let xml = format!(
            "<X3D><Scene><Shape><Appearance><UnlitMaterial emissiveColor='{} {} {}' transparency='{}'/></Appearance>\
             <Rectangle2D size='{side} {side}'/></Shape></Scene></X3D>",
            color.x,
            color.y,
            color.z,
            1.0 - color.w
        );
        let child = parse_str(&xml)?;
        let id = self.scene.nodes.len() as u32;
        self.scene.nodes.push(TransformNode { parent: Some(0), local: Local::Fixed(m), world: m });
        self.scene.splice(&child, m, id, (&[], &[], None, self.layer), &[], "a Layer's Background");
        Ok(())
    }

    /// A Layer's or LayoutLayer's children, in its Viewport, under its Layout.
    fn layer_contents(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        if let Some(v) = self.child(n, &["Viewport"])?
            && self.layer != 0
        {
            let b: Vec<f32> = v.field_or("clipBoundary", vec![0.0, 1.0, 0.0, 1.0])?;
            let get = |i: usize, d: f32| b.get(i).copied().unwrap_or(d).clamp(0.0, 1.0);
            self.scene.layers[self.layer as usize].clip = [get(0, 0.0), get(1, 1.0), get(2, 0.0), get(3, 1.0)];
        }
        self.laid_out(n, world, depth)
    }

    /// X3D LayoutGroup: its Layout places it in the enclosing one's rectangle.
    fn layout_group(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        if self.child(n, &["Viewport"])?.is_some() {
            self.scene.report.approximated("LayoutGroup viewport (not clipped to it)");
        }
        if !matches!(self.scene.layer(self.layer).camera, crate::layering::LayerCamera::Ortho { .. }) {
            self.scene.report.approximated("LayoutGroup outside a LayoutLayer (laid out as in one)");
        }
        self.laid_out(n, world, depth)
    }

    /// Children under a `Local::Layout` node when `n` has a Layout (`Scene::set_viewport` places it).
    fn laid_out(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        let Some(l) = self.child(n, &["Layout"])? else { return self.children(n, world, depth) };
        let strings = |f: &str| -> Result<Vec<String>> { l.field_or(f, Vec::new()) };
        let layout = crate::layering::Layout::from_fields(
            &strings("align")?,
            &l.field_or::<Vec<f32>>("offset", Vec::new())?,
            &strings("offsetUnits")?,
            &l.field_or::<Vec<f32>>("size", Vec::new())?,
            &strings("sizeUnits")?,
            &strings("scaleMode")?,
        );
        let id = self.scene.nodes.len() as u32;
        self.scene.nodes.push(TransformNode { parent: Some(self.node()), local: Local::Layout(Mat4::IDENTITY), world });
        let b = self.scene.layouts.len() as u32;
        self.scene.layouts.push(crate::layering::LayoutBox {
            layout,
            node: id,
            parent: self.layouts.last().copied(),
            layer: self.layer,
        });
        self.layouts.push(b);
        self.node_stack.push(id);
        let result = self.children(n, world, depth);
        self.node_stack.pop();
        self.layouts.pop();
        result
    }

    /// The first Viewpoint or OrthoViewpoint of a Layer is its camera (not one of the viewer's).
    fn layer_viewpoint(&mut self, n: Node<'a, 'i>, world: Mat4) -> Result<()> {
        use crate::layering::LayerCamera;
        let layer = &self.scene.layers[self.layer as usize];
        if layer.camera != LayerCamera::Main {
            if layer.camera != LayerCamera::LAYOUT {
                self.scene.report.approximated("a second Viewpoint in a Layer (the first is its camera)");
            }
            return Ok(());
        }
        let (_, rotation, _) = world.to_scale_rotation_translation();
        let position = world.transform_point3(n.field_or("position", Vec3::new(0.0, 0.0, 10.0))?);
        let orientation = rotation * n.field_or("orientation", Quat::IDENTITY)?;
        let camera = if n.has_tag_name("OrthoViewpoint") {
            let f: Vec<f32> = n.field_or("fieldOfView", vec![-1.0, -1.0, 1.0, 1.0])?;
            let get = |i: usize, d: f32| f.get(i).copied().unwrap_or(d);
            LayerCamera::Ortho {
                position,
                orientation,
                field_of_view: [get(0, -1.0), get(1, -1.0), get(2, 1.0), get(3, 1.0)],
            }
        } else {
            LayerCamera::Perspective {
                position,
                orientation,
                field_of_view: n.field_or("fieldOfView", std::f32::consts::FRAC_PI_4)?,
            }
        };
        self.scene.layers[self.layer as usize].camera = camera;
        Ok(())
    }

    /// The first `Fog` (a visibilityRange of 0 turns fog off, 19775-1 section 24.2.1).
    fn fog(&mut self, n: Node<'a, 'i>) -> Result<()> {
        if std::mem::replace(&mut self.seen_fog, true) {
            return Ok(());
        }
        let range: f32 = n.field_or("visibilityRange", 0.0)?;
        if range > 0.0 {
            let kind: String = n.attribute("fogType").unwrap_or("LINEAR").trim().trim_matches('"').to_owned();
            self.scene.fog = Some(Fog {
                color: n.field_or("color", Vec3::ONE)?,
                exponential: kind.eq_ignore_ascii_case("EXPONENTIAL") || kind.eq_ignore_ascii_case("EXPONENTIAL2"),
                visibility_range: range,
            });
            if kind.eq_ignore_ascii_case("EXPONENTIAL2") {
                self.scene.report.approximated("Fog EXPONENTIAL2 (drawn as EXPONENTIAL)");
            }
        }
        Ok(())
    }

    fn background(&mut self, n: Node<'a, 'i>) -> Result<()> {
        if std::mem::replace(&mut self.seen_background, true) {
            return Ok(()); // only the first Background is bound
        }
        let mut b = Background {
            sky_colors: n.field_or("skyColor", vec![Vec3::ZERO])?,
            sky_angles: n.field_or("skyAngle", Vec::new())?,
            ground_colors: n.field_or("groundColor", Vec::new())?,
            ground_angles: n.field_or("groundAngle", Vec::new())?,
            transparency: n.field_or("transparency", 0.0)?,
            panorama: Default::default(),
        };
        // GPU cube-face order: +X −X +Y −Y +Z −Z; X3D's front is −Z, back +Z.
        let order = ["right", "left", "top", "bottom", "back", "front"];
        for (slot, face) in b.panorama.iter_mut().zip(order) {
            if n.has_tag_name("TextureBackground") {
                let long = format!("{face}Texture");
                let child =
                    elements(n).find(|c| matches!(c.attribute("containerField"), Some(f) if f == face || f == long));
                if let Some(c) = child {
                    let c = self.resolve(c)?;
                    *slot = self.texture(c)?;
                }
            } else {
                let urls: Vec<String> = n.field_or(&format!("{face}Url"), Vec::new())?;
                if !urls.is_empty() {
                    *slot = self.texture_from_urls(n, &urls)?;
                }
            }
        }
        if b.ground_colors.len() > b.ground_angles.len() + 1 || b.sky_colors.len() > b.sky_angles.len() + 1 {
            self.scene.report.warn(format!("{}: more colours than angles + 1; the extra ones are ignored", n.label()));
        }
        self.scene.background = b;
        Ok(())
    }

    // --- ROUTEs -------------------------------------------------------------

    /// Turn every ROUTE into an edge of the event graph. Routes whose ends
    /// we can't animate are counted in the report.
    /// The loss report's promise is "counted, never silently dropped". Nodes
    /// the loader never looks at (children of an Appearance or a geometry,
    /// sensors it has no use for, volume styles...) used to vanish without a
    /// word; the 260-node audit found 98 of them. Any element that the support
    /// table calls skipped, and that nothing above has reported by name, is
    /// counted here: behaviour-like nodes under "ignored" (a still is drawn),
    /// the rest under "unsupported".
    fn count_silent_drops(&mut self, scene_el: Node<'_, '_>) {
        use crate::support::{Support, static_support};
        let mut seen: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        let route_sources: HashSet<&str> = scene_el
            .descendants()
            .filter(|n| n.has_tag_name("ROUTE"))
            .filter_map(|n| n.attribute("fromNode"))
            .collect();
        for e in scene_el.descendants().filter(|n| n.is_element() && !std::ptr::eq(n, &scene_el)) {
            let name = e.name();
            if name == "Scene" || !name.starts_with(|c: char| c.is_ascii_uppercase()) || name.starts_with("Proto") {
                continue;
            }
            // A sensor that no ROUTE reads runs for nothing: counted too.
            let sensor = POINTER_SENSORS.contains(&name)
                || ENV_SENSORS.contains(&name)
                || crate::picking::PICK_SENSORS.contains(&name);
            let unread = sensor && e.attribute("DEF").is_none_or(|d| !route_sources.contains(d));
            if static_support(name) == Support::Skipped && !sensor || unread {
                *seen.entry(name.to_owned()).or_default() += 1;
            }
        }
        let r = &mut self.scene.report;
        for (name, count) in seen {
            let reported = |m: &std::collections::BTreeMap<String, usize>| {
                m.keys().any(|k| k == &name || k.starts_with(&format!("{name} ")))
            };
            if reported(&r.unsupported) || reported(&r.approximated) || reported(&r.ignored) {
                continue;
            }
            for _ in 0..count {
                if is_behaviour(&name) {
                    r.ignored(&format!("{name} (not run: this renderer draws a still)"));
                } else {
                    r.unsupported(&name);
                }
            }
        }
    }

    /// A Script with Wasm code: its url, fields and bulk bindings. `None` for any other Script.
    fn script_decl(&mut self, n: Node<'a, 'i>, def: &str) -> Option<crate::scene::ScriptDecl> {
        let url: Vec<String> = n.field_or("url", Vec::new()).unwrap_or_default();
        let code = |u: &String| {
            let u = u.trim();
            u.ends_with(".wasm")
                || u.starts_with("data:application/wasm")
                || u.ends_with(".wgsl")
                || u.starts_with("data:text/wgsl")
        };
        // ECMAScript: inline in a url, or in the element's CDATA (XML puts the code there).
        let strip = |c: &str| -> Option<String> {
            let c = c.trim_start();
            let lower = c.get(..11).unwrap_or_default().to_ascii_lowercase();
            ["ecmascript:", "javascript:", "vrmlscript:"]
                .iter()
                .any(|p| lower.starts_with(p))
                .then(|| c[11..].to_owned())
        };
        let cdata: String = n.children().filter(Node::is_text).filter_map(|c| c.text()).collect();
        let source = if url.iter().any(code) {
            None
        } else if let Some(s) = url.iter().find_map(|u| strip(u)) {
            Some(s)
        } else if !cdata.trim().is_empty() {
            Some(strip(&cdata).unwrap_or(cdata))
        } else {
            None
        };
        let js_file = url.iter().any(|u| u.trim().ends_with(".js") || u.trim().ends_with(".mjs"));
        if !url.iter().any(code) && source.is_none() && !js_file {
            self.scene.report.ignored("Script without code");
            return None;
        }
        let fields = elements(n)
            .filter(|c| c.has_tag_name("field"))
            .map(|c| crate::scene::ScriptField {
                name: c.attribute("name").unwrap_or_default().to_owned(),
                ty: c.attribute("type").unwrap_or_default().to_owned(),
                access: c.attribute("accessType").unwrap_or_default().to_owned(),
                value: c.attribute("value").unwrap_or_default().to_owned(),
            })
            .collect();
        let mut binds = Vec::new();
        let mut meta = Vec::new();
        // `elements` skips metadata, and the binding is metadata: look at the raw children.
        for m in n.children().filter(|c| c.has_tag_name("MetadataString")) {
            let v: Vec<String> = m.field_or("value", Vec::new()).unwrap_or_default();
            if m.attribute("name") != Some("bind") {
                meta.push((m.attribute("name").unwrap_or_default().to_owned(), v));
                continue;
            }
            let (Some(group), Some(field)) = (v.first(), v.get(1)) else { continue };
            let Some(&g) = self.defs.get(group.as_str()) else {
                self.scene.report.ignored(&format!("Script bind to unknown DEF {group}"));
                continue;
            };
            let writable = v.get(2).is_none_or(|a| a.contains('w'));
            if g.has_tag_name("GaussianSplats") {
                if !matches!(field.as_str(), "positions" | "velocity" | "mass") {
                    self.scene
                        .report
                        .ignored(&format!("Script bind to GaussianSplats.{field} (only positions, velocity and mass)"));
                    continue;
                }
                let splat = self.splat_of.get(&g.id()).copied();
                binds.push(crate::scene::ScriptBind { field: field.clone(), writable, targets: Vec::new(), splat });
                continue;
            }
            let kids: Vec<Node<'a, 'i>> = elements(g).filter(|c| c.has_tag_name("Transform")).collect();
            let targets = kids.into_iter().filter_map(|c| self.anim_node_of(c, group)).collect();
            binds.push(crate::scene::ScriptBind { field: field.clone(), writable, targets, splat: None });
        }
        // SFNode / MFNode fields: the nodes inside them (USE resolved), for ECMAScript node access.
        let mut nodes = Vec::new();
        if source.is_some() || url.iter().any(|u| u.trim().ends_with(".js")) {
            let node_fields: Vec<(String, Vec<Node<'a, 'i>>)> = elements(n)
                .filter(|c| c.has_tag_name("field") && c.attribute("type").is_some_and(|t| t.ends_with("Node")))
                .map(|c| (c.attribute("name").unwrap_or_default().to_owned(), elements(c).collect()))
                .collect();
            let mut budget = 256;
            for (name, kids) in node_fields {
                let refs = kids.into_iter().filter_map(|k| self.node_ref(k, 0, &mut budget)).collect();
                nodes.push((name, refs));
            }
        }
        let decl = crate::scene::ScriptDecl { anim: 0, def: def.to_owned(), url, fields, binds, meta, source, nodes };
        if decl.is_ecmascript() {
            if !cfg!(feature = "ecmascript") {
                self.scene.report.ignored("Script with ECMAScript code (build with the `ecmascript` feature)");
            }
        } else {
            self.scene.report.approximated(if decl.is_wgsl() {
                "Script with WGSL code (compute ROUTE, project extension; runs only with a GPU host)"
            } else {
                "Script with Wasm code (project extension; runs only with a ScriptHost)"
            });
        }
        Some(decl)
    }

    fn wire_routes(&mut self, doc: &'a Document<'i>) {
        let inside_proto = |n: &Node| n.ancestors().any(|a| a.has_tag_name("ProtoDeclare"));
        // Every Script with a DEF gets its node, routed or not: it may only tick.
        let scripts: Vec<&str> = doc
            .descendants()
            .filter(|n| n.has_tag_name("Script") && !inside_proto(n))
            .filter_map(|n| n.attribute("DEF"))
            .collect();
        for def in scripts {
            self.anim_node(def);
        }
        // So does every metadata value node, Inline and LoadSensor with a DEF: read and set without a ROUTE
        // (19775-1 7.2.4.3, 9.4).
        let metadata: Vec<&str> = doc
            .descendants()
            .filter(|n| {
                matches!(
                    n.tag_name().name(),
                    "MetadataBoolean"
                        | "MetadataInteger"
                        | "MetadataFloat"
                        | "MetadataDouble"
                        | "MetadataString"
                        // An Inline's load and url, and a LoadSensor's outcome, are there for SAI too (9.4).
                        | "Inline"
                        | "LoadSensor"
                ) && !inside_proto(n)
            })
            .filter_map(|n| n.attribute("DEF"))
            .collect();
        for def in metadata {
            self.anim_node(def);
        }
        // EXPORTed nodes (9.2.6) get their node too, so a file that Inlines this one can route to them.
        let exports: Vec<(&str, &str)> = doc
            .descendants()
            .filter(|n| n.has_tag_name("EXPORT") && !inside_proto(n))
            .filter_map(|n| {
                let local = n.attribute("localDEF")?;
                Some((n.attribute("AS").unwrap_or(local), local))
            })
            .collect();
        for (alias, local) in exports {
            if self.anim_node(local).is_some() {
                self.scene.exports.push((alias.to_owned(), local.to_owned()));
            } else {
                self.scene.report.warn(format!("EXPORT {local}: not a node that takes or sends events"));
            }
        }
        // DEFs shared over the network (S8, `MetadataString name='sync'`) get their node too, routed or not.
        let synced: Vec<&str> = doc
            .descendants()
            .filter(|n| n.has_tag_name("MetadataString") && n.attribute("name") == Some("sync") && !inside_proto(n))
            .flat_map(|m| {
                m.attribute("value").unwrap_or_default().split('"').skip(1).step_by(2).filter(|d| !d.is_empty())
            })
            .collect();
        for def in synced {
            if !self.scene.shared.iter().any(|d| d == def) {
                self.scene.shared.push(def.to_owned());
            }
            if self.anim_node(def).is_none() {
                self.scene.report.warn(format!("sync: {def} is not a node that can take edits"));
            }
        }
        for r in doc.descendants().filter(|n| n.has_tag_name("ROUTE") && !inside_proto(n)) {
            let (Some(from), Some(from_field), Some(to), Some(to_field)) =
                (r.attribute("fromNode"), r.attribute("fromField"), r.attribute("toNode"), r.attribute("toField"))
            else {
                continue;
            };
            let known = |d: &&str| self.defs.contains_key(d) || self.import_node_exists(doc, d);
            if let Some(missing) = [from, to].into_iter().find(|d| !known(d)) {
                self.scene
                    .report
                    .warn(format!("ROUTE {from}.{from_field} → {to}.{to_field}: no DEF named '{missing}'"));
                continue;
            }
            let kind = |def: &str| self.defs.get(def).map_or("?", |n| n.tag_name().name());
            let (from_kind, to_kind) = (kind(from), kind(to));
            let from_type = self.defs.get(from).and_then(|n| field_type(*n, field_name(from_field), true));
            let to_def = self.defs.get(to).copied();
            let ids = (self.anim_node(from), self.anim_node(to));
            let mismatch = ids.1.and_then(|to_id| -> Option<(&'static str, &'static str)> {
                let a = from_type?;
                let b = to_def.and_then(|n| field_type(n, field_name(to_field), false)).or_else(|| {
                    let f = field_name(to_field);
                    crate::access::fields_of(&self.scene.animation.nodes, to_id)
                        .iter()
                        .find(|(n, _)| *n == f)
                        .map(|p| p.1)
                })?;
                (a != b).then_some((a, b))
            });
            // Pairs the cascade carries anyway (one value representation, or one value into a list
            // of that kind): followed, with a warning, since another browser may refuse them.
            let close = mismatch.is_some_and(|(a, b)| {
                let base = |t: &'static str| match &t[2..] {
                    "Color" | "Vec3f" => "Vec3f",
                    "Time" | "Double" => "Double",
                    "ColorRGBA" | "Vec4f" => "Vec4f",
                    other => other,
                };
                base(a) == base(b)
            });
            match ids {
                // A node kept only for its `visible` events takes nothing else.
                (Some(_), Some(to))
                    if matches!(self.scene.animation.nodes[to as usize], AnimNode::Target(Target::Visible(_)))
                        && field_name(to_field) != "visible" =>
                {
                    self.scene.report.ignored(&format!("ROUTE to {to_kind}.{}", field_name(to_field)));
                }
                // A field the event graph does not animate on this node: say so rather than drop its events.
                (Some(_), Some(to))
                    if !route_target_takes(&self.scene.animation.nodes[to as usize], field_name(to_field)) =>
                {
                    self.scene
                        .report
                        .ignored(&format!("ROUTE to {to_kind}.{} (not animated here)", field_name(to_field)));
                }
                // 19775-1 4.4.8.2: a ROUTE joins fields of one type. Where both ends' types are
                // known and differ, the far end could not use the events: the ROUTE is refused, both
                // types named. SFVec3f and SFColor share a value here, so that pair is followed.
                (Some(_), Some(_)) if mismatch.is_some() && !close => {
                    let (a, b) = mismatch.unwrap_or_default();
                    self.scene.report.warn(format!(
                        "ROUTE {from}.{from_field} ({a}) → {to}.{to_field} ({b}): the types differ; not followed"
                    ));
                }
                (Some(from), Some(to)) => {
                    if let Some((a, b)) = mismatch {
                        self.scene.report.warn(format!(
                            "ROUTE {}.{from_field} ({a}) → {}.{to_field} ({b}): X3D wants one type; followed",
                            r.attribute("fromNode").unwrap_or_default(),
                            r.attribute("toNode").unwrap_or_default()
                        ));
                    }
                    // A CoordinateInterpolator into a Coordinate: the morph takes the interpolator's rows.
                    if let (
                        AnimNode::Behaviour(Behaviour::Interpolator { key, values: KeyValues::Coords(rows) }),
                        AnimNode::Target(Target::Coordinate(m)),
                    ) = (&self.scene.animation.nodes[from as usize], &self.scene.animation.nodes[to as usize])
                    {
                        let (key, rows, m) = (key.clone(), rows.clone(), *m as usize);
                        let morph = &mut self.scene.morphs[m];
                        if rows.len() == key.len() * morph.polys.points.len() {
                            (morph.key, morph.rows) = (key, rows);
                        } else {
                            self.scene.report.warn(format!(
                                "CoordinateInterpolator into {}: {} values for {} keys × {} points; not run",
                                morph.def,
                                rows.len(),
                                key.len(),
                                morph.polys.points.len()
                            ));
                        }
                    }
                    self.scene.animation.routes.push(Route {
                        from,
                        from_field: field_name(from_field).to_owned(),
                        to,
                        to_field: field_name(to_field).to_owned(),
                    });
                }
                (None, _) => self.scene.report.ignored(&format!("ROUTE from {from_kind}")),
                (_, None) => self.scene.report.ignored(&format!("ROUTE to {to_kind}.{}", field_name(to_field))),
            }
        }
        // IMPORTs reach the Inlines loaded now; later loads connect their own (crate::inline).
        for i in 0..self.scene.inlines.len() {
            self.scene.connect_imports(i);
        }
    }

    /// Whether `def` is the name an IMPORT gives (its AS, or its importedDEF).
    fn import_node_exists(&self, doc: &Document<'i>, def: &str) -> bool {
        doc.descendants()
            .any(|i| i.has_tag_name("IMPORT") && i.attribute("AS").or_else(|| i.attribute("importedDEF")) == Some(def))
    }

    /// The event-graph node for a DEF name, created on first use.
    /// A chaser or damper from its fields (X3D 4 Followers; see [`crate::follow`]).
    fn follower(&self, n: Node<'a, 'i>, kind: crate::follow::Kind, damper: bool) -> Option<crate::follow::Follower> {
        use crate::follow::{Fv, Kind};
        use crate::runtime::Value;
        let read = |field: &str| -> Option<Fv> {
            let v = match kind {
                Kind::Scalar => Value::Float(n.field_or(field, 0.0f32).ok()?),
                Kind::Vec2 => Value::Vec2(n.field_or(field, glam::Vec2::ZERO).ok()?),
                Kind::Vec3 | Kind::Color => Value::Vec3(n.field_or(field, glam::Vec3::ZERO).ok()?),
                Kind::Rotation => Value::Rotation(n.field_or(field, glam::Quat::IDENTITY).ok()?),
            };
            Fv::from_value(kind, v)
        };
        let value = read("initialValue")?;
        let destination = read("initialDestination")?;
        let now = crate::runtime::LOAD_TIME;
        Some(if damper {
            crate::follow::Follower::damper(
                kind,
                f64::from(n.field_or("tau", 0.3f32).unwrap_or(0.3)),
                n.field_or("order", 3).unwrap_or(3),
                n.field_or("tolerance", -1.0f32).unwrap_or(-1.0),
                value,
                destination,
                now,
            )
        } else {
            crate::follow::Follower::chaser(
                kind,
                f64::from(n.field_or("duration", 1.0f32).unwrap_or(1.0)),
                value,
                destination,
                now,
            )
        })
    }

    /// An MF follower: a template follower (its tau, order, tolerance or duration) and the arrays.
    fn mf_follower(
        &self,
        n: Node<'a, 'i>,
        kind: crate::follow::Kind,
        damper: bool,
    ) -> Option<crate::follow::MfFollower> {
        use crate::follow::{Follower, Fv, Kind};
        let read = |field: &str| -> Vec<Fv> {
            match kind {
                Kind::Vec2 => n
                    .field_or::<Vec<glam::Vec2>>(field, Vec::new())
                    .unwrap_or_default()
                    .into_iter()
                    .map(|p| Fv::Lin(p.extend(0.0).extend(0.0)))
                    .collect(),
                _ => n
                    .field_or::<Vec<Vec3>>(field, Vec::new())
                    .unwrap_or_default()
                    .into_iter()
                    .map(|p| Fv::Lin(p.extend(0.0)))
                    .collect(),
            }
        };
        let now = crate::runtime::LOAD_TIME;
        let zero = Fv::Lin(glam::Vec4::ZERO);
        let template = if damper {
            Follower::damper(
                kind,
                f64::from(n.field_or("tau", 0.3f32).unwrap_or(0.3)),
                n.field_or("order", 3).unwrap_or(3),
                n.field_or("tolerance", -1.0f32).unwrap_or(-1.0),
                zero,
                zero,
                now,
            )
        } else {
            Follower::chaser(kind, f64::from(n.field_or("duration", 1.0f32).unwrap_or(1.0)), zero, zero, now)
        };
        Some(crate::follow::MfFollower::new(&template, &read("initialValue"), &read("initialDestination"), now))
    }

    fn anim_node(&mut self, def: &str) -> Option<u32> {
        match self.defs.get(def) {
            Some(&n) => self.anim_node_of(n, def),
            None => self.import_node(def),
        }
    }

    /// The node an `<IMPORT inlineDEF importedDEF AS>` names (9.2.5), created on first use.
    fn import_node(&mut self, def: &str) -> Option<u32> {
        let doc = self.defs.values().next()?.document();
        let import = doc.descendants().find(|i| {
            i.has_tag_name("IMPORT") && i.attribute("AS").or_else(|| i.attribute("importedDEF")) == Some(def)
        })?;
        if let Some(&id) = self.anim_ids.get(&import.id()) {
            return Some(id);
        }
        let inline = *self.defs.get(import.attribute("inlineDEF")?)?;
        let slot = *self.inline_slots.get(&inline.id())?.first()?;
        let name = import.attribute("importedDEF")?.to_owned();
        let id = self.scene.animation.nodes.len() as u32;
        self.scene.animation.nodes.push(AnimNode::Behaviour(Behaviour::Import { slot, name }));
        self.scene.animation.names.push(def.to_owned());
        self.anim_ids.insert(import.id(), id);
        Some(id)
    }

    /// The event-graph node for element `n` (named `def` in messages), created on first use.
    fn anim_node_of(&mut self, n: Node<'a, 'i>, def: &str) -> Option<u32> {
        if let Some(&id) = self.anim_ids.get(&n.id()) {
            return Some(id);
        }
        // Lenient: a field that doesn't parse falls back to its default.
        let key: Vec<f32> = n.field_or("key", Vec::new()).unwrap_or_default();
        let interp = |values| AnimNode::Behaviour(Behaviour::Interpolator { key: key.clone(), values });
        let values = |n: Node<'a, 'i>| -> Option<KeyValues> {
            Some(match n.name() {
                "ScalarInterpolator" => KeyValues::Float(n.field_or("keyValue", Vec::new()).ok()?),
                "PositionInterpolator" => KeyValues::Vec3(n.field_or("keyValue", Vec::new()).ok()?),
                "PositionInterpolator2D" => KeyValues::Vec2(n.field_or("keyValue", Vec::new()).ok()?),
                "ColorInterpolator" => KeyValues::Color(n.field_or("keyValue", Vec::new()).ok()?),
                "OrientationInterpolator" => KeyValues::Rotation(n.field_or("keyValue", Vec::new()).ok()?),
                "IntegerSequencer" => KeyValues::Int(n.field_or("keyValue", Vec::new()).ok()?),
                "BooleanSequencer" => KeyValues::Bool(n.field_or("keyValue", Vec::new()).ok()?),
                "CoordinateInterpolator" => KeyValues::Coords(n.field_or("keyValue", Vec::new()).ok()?),
                "NormalInterpolator" => KeyValues::Normals(n.field_or("keyValue", Vec::new()).ok()?),
                "CoordinateInterpolator2D" => KeyValues::Coords2D(n.field_or("keyValue", Vec::new()).ok()?),
                _ => return None,
            })
        };
        let users = self.users.get(&n.id()).cloned().unwrap_or_default();
        let node = if let Some(v) = values(n) {
            match v {
                KeyValues::Int(_) | KeyValues::Bool(_) => {
                    AnimNode::Behaviour(Behaviour::Sequencer { key: key.clone(), values: v, at: None })
                }
                v => interp(v),
            }
        } else {
            match n.name() {
                "TimeSensor" => AnimNode::Behaviour(Behaviour::TimeSensor {
                    // SFTime is a double: read it as one (an f32 loses sub-microsecond cycles).
                    cycle: n.field_or("cycleInterval", 1.0f64).unwrap_or(1.0).max(1e-6),
                    looping: n.field_or("loop", false).unwrap_or(false),
                    start: n.field_or("startTime", 0.0f64).unwrap_or(0.0),
                    stop: n.field_or("stopTime", 0.0f64).unwrap_or(0.0),
                    enabled: n.field_or("enabled", true).unwrap_or(true),
                    active: false,
                    finished: f64::NAN,
                    timing: Box::new(crate::runtime::Timing::new(
                        n.field_or("pauseTime", 0.0f64).unwrap_or(0.0),
                        n.field_or("resumeTime", 0.0f64).unwrap_or(0.0),
                    )),
                }),
                // Only a Viewpoint the scene drew becomes a source; the first is bound at load.
                "Viewpoint" | "OrthoViewpoint" | "GeoViewpoint" => {
                    let index = *users.first()?;
                    AnimNode::Behaviour(Behaviour::Viewpoint { index, pending: index == 0 })
                }
                "RigidBody"
                | "RigidBodyCollection"
                | "BallJoint"
                | "SingleAxisHingeJoint"
                | "SliderJoint"
                | "UniversalJoint"
                | "DoubleAxisHingeJoint"
                | "MotorJoint" => {
                    let &part = self.physics_ids.get(&n.id())?;
                    AnimNode::Behaviour(Behaviour::Physics { part, inputs: Vec::new() })
                }
                "CollisionSensor" => {
                    let &index = self.sensor_ids.get(&n.id())?;
                    AnimNode::Behaviour(Behaviour::CollisionSensor { index })
                }
                name if crate::follow::mf_kind_of(name).is_some() => {
                    let (kind, damper) = crate::follow::mf_kind_of(name)?;
                    AnimNode::Behaviour(Behaviour::MfFollower(Box::new(self.mf_follower(n, kind, damper)?)))
                }
                name if crate::follow::kind_of(name).is_some() => {
                    let (kind, damper) = crate::follow::kind_of(name)?;
                    AnimNode::Behaviour(Behaviour::Follower(Box::new(self.follower(n, kind, damper)?)))
                }
                // Evaluated exactly at each fraction, a knot value (27.4.5, 27.4.7, 27.4.9).
                "NurbsPositionInterpolator" | "NurbsOrientationInterpolator" => {
                    let points = self.points(n).ok()?.iter().map(|p| p.as_dvec3()).collect();
                    AnimNode::Behaviour(Behaviour::NurbsCurve {
                        eval: Box::new(crate::nurbs::CurveEval {
                            points,
                            weight: n.field_or("weight", Vec::new()).unwrap_or_default(),
                            knot: n.field_or("knot", Vec::new()).unwrap_or_default(),
                            order: n.field_or("order", 3).unwrap_or(3),
                        }),
                        orientation: n.has_tag_name("NurbsOrientationInterpolator"),
                    })
                }
                "NurbsSurfaceInterpolator" => {
                    let points = self.points(n).ok()?.iter().map(|p| p.as_dvec3()).collect();
                    let f = |name| n.field_or::<Vec<f64>>(name, Vec::new()).unwrap_or_default();
                    AnimNode::Behaviour(Behaviour::NurbsSurface(Box::new(crate::nurbs::SurfaceEval {
                        points,
                        weight: f("weight"),
                        nu: n.field_or("uDimension", 0).unwrap_or(0),
                        nv: n.field_or("vDimension", 0).unwrap_or(0),
                        u_knot: f("uKnot"),
                        v_knot: f("vKnot"),
                        u_order: n.field_or("uOrder", 3).unwrap_or(3),
                        v_order: n.field_or("vOrder", 3).unwrap_or(3),
                    })))
                }
                "SplinePositionInterpolator" | "SplinePositionInterpolator2D" | "SplineScalarInterpolator" => {
                    let (values, velocity, dims): (Vec<Vec4>, Vec<Vec4>, u8) = match n.name() {
                        "SplineScalarInterpolator" => {
                            let f = |name| n.field_or::<Vec<f32>>(name, Vec::new()).unwrap_or_default();
                            let v4 = |v: Vec<f32>| v.into_iter().map(|x| Vec4::new(x, 0.0, 0.0, 0.0)).collect();
                            (v4(f("keyValue")), v4(f("keyVelocity")), 1)
                        }
                        "SplinePositionInterpolator2D" => {
                            let f = |name| n.field_or::<Vec<Vec2>>(name, Vec::new()).unwrap_or_default();
                            let v4 = |v: Vec<Vec2>| v.into_iter().map(|x| x.extend(0.0).extend(0.0)).collect();
                            (v4(f("keyValue")), v4(f("keyVelocity")), 2)
                        }
                        _ => {
                            let f = |name| n.field_or::<Vec<Vec3>>(name, Vec::new()).unwrap_or_default();
                            let v4 = |v: Vec<Vec3>| v.into_iter().map(|x| x.extend(0.0)).collect();
                            (v4(f("keyValue")), v4(f("keyVelocity")), 3)
                        }
                    };
                    AnimNode::Behaviour(Behaviour::Spline(Box::new(crate::interp::Spline::new(
                        &key,
                        &values,
                        &velocity,
                        n.field_or("closed", false).unwrap_or(false),
                        n.field_or("normalizeVelocity", false).unwrap_or(false),
                        dims,
                    ))))
                }
                "SquadOrientationInterpolator" => {
                    AnimNode::Behaviour(Behaviour::Squad(Box::new(crate::interp::Squad::new(
                        &key,
                        &n.field_or::<Vec<Quat>>("keyValue", Vec::new()).unwrap_or_default(),
                    ))))
                }
                "EaseInEaseOut" => AnimNode::Behaviour(Behaviour::Ease {
                    key: key.clone(),
                    ease: n.field_or("easeInEaseOut", Vec::new()).unwrap_or_default(),
                }),
                "BooleanFilter" => AnimNode::Behaviour(Behaviour::BooleanFilter),
                "MetadataBoolean" | "MetadataInteger" | "MetadataFloat" | "MetadataDouble" | "MetadataString" => {
                    use crate::runtime::List;
                    let list = match n.name() {
                        "MetadataBoolean" => List::Bool(n.field_or("value", Vec::new()).unwrap_or_default()),
                        "MetadataInteger" => List::Int(n.field_or("value", Vec::new()).unwrap_or_default()),
                        "MetadataFloat" => List::Float(n.field_or("value", Vec::new()).unwrap_or_default()),
                        "MetadataDouble" => List::Time(n.field_or("value", Vec::new()).unwrap_or_default()),
                        _ => List::Str(n.field_or("value", Vec::new()).unwrap_or_default()),
                    };
                    AnimNode::Behaviour(Behaviour::Metadata(Box::new(list)))
                }
                "BooleanToggle" => AnimNode::Behaviour(Behaviour::BooleanToggle {
                    state: n.field_or("toggle", false).unwrap_or(false),
                }),
                "TimeTrigger" => AnimNode::Behaviour(Behaviour::TimeTrigger),
                "Script" => {
                    let decl = self.script_decl(n, def)?;
                    self.scene.scripts.push(decl);
                    AnimNode::Behaviour(Behaviour::Script { slot: self.scene.scripts.len() as u32 - 1 })
                }
                "BooleanTrigger" => AnimNode::Behaviour(Behaviour::BooleanTrigger),
                "LoadSensor" => {
                    use crate::inline::Watched;
                    let enabled = n.field_or("enabled", true).unwrap_or(true);
                    let watched: Vec<Node<'a, 'i>> = elements(n).filter_map(|c| self.resolve(c).ok()).collect();
                    // An Inline is watched through its slots; other url objects were read at load.
                    let watch = (watched.iter())
                        .flat_map(|&c| match self.inline_slots.get(&c.id()) {
                            Some(slots) if c.has_tag_name("Inline") => {
                                slots.iter().map(|&s| Watched::Slot(s)).collect()
                            }
                            _ => vec![Watched::Fixed(self.url_loads(c))],
                        })
                        .collect();
                    AnimNode::Behaviour(Behaviour::LoadSensor { watch, pending: enabled, enabled })
                }
                "Inline" => AnimNode::Behaviour(Behaviour::Inline {
                    slots: self.inline_slots.get(&n.id()).cloned().unwrap_or_default(),
                    load: n.field_or("load", true).unwrap_or(true),
                    requests: Vec::new(),
                }),
                "IntegerTrigger" => {
                    AnimNode::Behaviour(Behaviour::IntegerTrigger { key: n.field_or("integerKey", -1).unwrap_or(-1) })
                }
                "TouchSensor" | "GeoTouchSensor" => {
                    // The grouping nodes around it, nearest first: a click on
                    // a group's geometry reaches the sensors beside it.
                    let groups = n
                        .ancestors()
                        .skip(1)
                        .filter(|a| {
                            a.is_element()
                                && (GROUPS.contains(&a.tag_name().name())
                                    || matches!(a.tag_name().name(), "Transform" | "Switch" | "LOD" | "Billboard"))
                        })
                        .map(|a| a.attribute("DEF").unwrap_or_default().to_owned())
                        .collect();
                    AnimNode::Behaviour(Behaviour::TouchSensor {
                        enabled: n.field_or("enabled", true).unwrap_or(true),
                        over: false,
                        active: false,
                        groups,
                        node: self.node(),
                        geo: n.has_tag_name("GeoTouchSensor").then(|| self.geo_system(n)),
                    })
                }
                "ProximitySensor" | "VisibilitySensor" | "TransformSensor" => {
                    let kind = match n.name() {
                        "ProximitySensor" => EnvKind::Proximity,
                        "VisibilitySensor" => EnvKind::Visibility,
                        _ => EnvKind::Transform { target: None },
                    };
                    if n.name() == "TransformSensor" {
                        // Its one node child is the targetObject (usually a USE), placed in `finish`
                        // once its Transform is in the tree.
                        match elements(n).next().and_then(|t| self.resolve(t).ok()) {
                            Some(t) if t.has_tag_name("Transform") => {
                                let id = self.scene.animation.nodes.len() as u32;
                                self.sensor_targets.push((id, t.id()));
                            }
                            Some(_) => self
                                .scene
                                .report
                                .approximated("TransformSensor targetObject that is not a Transform (never inside)"),
                            None => self.scene.report.ignored("TransformSensor without a targetObject"),
                        }
                    }
                    AnimNode::Behaviour(Behaviour::Env(Box::new(EnvSensor::new(
                        kind,
                        self.node(),
                        n.field_or("center", Vec3::ZERO).unwrap_or(Vec3::ZERO),
                        n.field_or("size", Vec3::ZERO).unwrap_or(Vec3::ZERO),
                        n.field_or("enabled", true).unwrap_or(true),
                    ))))
                }
                "Collision" => {
                    let &(node, center, size, enabled) = self.collisions.get(&n.id())?;
                    let grown = size + Vec3::splat(2.0 * self.avatar_radius);
                    AnimNode::Behaviour(Behaviour::Env(Box::new(EnvSensor::new(
                        EnvKind::Collision,
                        node,
                        center,
                        grown,
                        enabled,
                    ))))
                }
                "KeySensor" => AnimNode::Behaviour(Behaviour::Key(Box::new(KeySensor::new(
                    n.field_or("enabled", true).unwrap_or(true),
                )))),
                "StringSensor" => AnimNode::Behaviour(Behaviour::Strings(Box::new(StringSensor::new(
                    n.field_or("enabled", true).unwrap_or(true),
                    n.field_or("deletionAllowed", true).unwrap_or(true),
                )))),
                "PlaneSensor" | "CylinderSensor" | "SphereSensor" => {
                    let kind = match n.name() {
                        "PlaneSensor" => DragKind::Plane {
                            min: n.field_or("minPosition", Vec2::ZERO).unwrap_or(Vec2::ZERO),
                            max: n.field_or("maxPosition", Vec2::NEG_ONE).unwrap_or(Vec2::NEG_ONE),
                            offset: n.field_or("offset", Vec3::ZERO).unwrap_or(Vec3::ZERO),
                        },
                        "CylinderSensor" => DragKind::Cylinder {
                            disk_angle: n.field_or("diskAngle", 0.262f32).unwrap_or(0.262),
                            min_angle: n.field_or("minAngle", 0.0f32).unwrap_or(0.0),
                            max_angle: n.field_or("maxAngle", -1.0f32).unwrap_or(-1.0),
                            offset: n.field_or("offset", 0.0f32).unwrap_or(0.0),
                        },
                        _ => {
                            DragKind::Sphere { offset: n.field_or("offset", Quat::IDENTITY).unwrap_or(Quat::IDENTITY) }
                        }
                    };
                    AnimNode::Behaviour(Behaviour::Drag(Box::new(Drag::new(
                        kind,
                        self.node(),
                        n.field_or("enabled", true).unwrap_or(true),
                        n.field_or("autoOffset", true).unwrap_or(true),
                        n.field_or("axisRotation", Quat::IDENTITY).unwrap_or(Quat::IDENTITY),
                    ))))
                }
                "LinePickSensor" | "PointPickSensor" | "PrimitivePickSensor" | "VolumePickSensor" => {
                    let shape = self.pick_shape(n)?;
                    let sensor = crate::picking::PickSensor::new(
                        self.node(),
                        shape,
                        n.attribute("intersectionType") == Some("GEOMETRY"),
                        crate::picking::SortOrder::parse(n.attribute("sortOrder").unwrap_or("CLOSEST")),
                        n.field_or("enabled", true).unwrap_or(true),
                    );
                    AnimNode::Behaviour(Behaviour::Pick(Box::new(sensor)))
                }
                "HAnimDisplacer" => {
                    let (skin, index) = *self.displacer_ids.get(&n.id())?;
                    AnimNode::Target(Target::Displacer { skin, index })
                }
                "HAnimMotion" => AnimNode::Target(Target::Motion(*self.motion_ids.get(&n.id())?)),
                "HAnimPose" => AnimNode::Target(Target::Pose(*self.pose_ids.get(&n.id())?)),
                "GeoLOD" => AnimNode::Behaviour(Behaviour::GeoLod { index: *self.geo_lod_ids.get(&n.id())? }),
                "MovieTexture" => AnimNode::Target(Target::Movie(self.movie_ids.get(&n.id())?.0)),
                "EspduTransform" => AnimNode::Target(Target::Espdu(*self.espdu_ids.get(&n.id())?)),
                "TransmitterPdu" | "SignalPdu" | "ReceiverPdu" => {
                    AnimNode::Target(Target::DisRadio(*self.radio_ids.get(&n.id())?))
                }
                "DISEntityManager" => AnimNode::Target(Target::DisManager(*self.manager_ids.get(&n.id())?)),
                name if crate::sound::is_sound_node(name) => {
                    AnimNode::Target(Target::Sound(n.attribute("DEF").unwrap_or(def).to_owned()))
                }
                "GeoLocation" => AnimNode::Target(Target::GeoLocation {
                    nodes: users,
                    system: self.geo_system(n),
                    coords: n.field_or("geoCoords", glam::DVec3::ZERO).unwrap_or_default(),
                }),
                "GeoPositionInterpolator" => {
                    let system = self.geo_system(n);
                    let values = n.field_or("keyValue", Vec::new()).unwrap_or_default();
                    let frame = self.geo_frame();
                    AnimNode::Behaviour(Behaviour::GeoInterpolator(Box::new(crate::geo::GeoInterpolator {
                        key: key.clone(),
                        values,
                        system,
                        frame,
                    })))
                }
                "GeoProximitySensor" => {
                    let system = self.geo_system(n);
                    let frame = self.geo_frame();
                    // X3D 3.3 renamed geoCenter to center; both are geospatial coordinates.
                    let field = if n.attribute("center").is_some() { "center" } else { "geoCenter" };
                    let gc = system.to_geocentric(n.field_or(field, glam::DVec3::ZERO).unwrap_or_default());
                    let world = self.scene.nodes[self.node() as usize].world;
                    let center = world.inverse().transform_point3(frame.to_scene(gc));
                    let mut e = EnvSensor::new(
                        EnvKind::Proximity,
                        self.node(),
                        center,
                        n.field_or("size", Vec3::ZERO).unwrap_or(Vec3::ZERO),
                        n.field_or("enabled", true).unwrap_or(true),
                    );
                    e.geo = Some((system, frame));
                    AnimNode::Behaviour(Behaviour::Env(Box::new(e)))
                }
                "Transform" | "GeoTransform" | "HAnimHumanoid" | "HAnimJoint" | "HAnimSite" => {
                    AnimNode::Target(Target::Transform {
                        nodes: users,
                        visible: self.visibility.get(&n.id()).cloned().unwrap_or_default(),
                    })
                }
                "Material" | "UnlitMaterial" | "PhysicalMaterial" | "TwoSidedMaterial" => {
                    AnimNode::Target(Target::Material(users))
                }
                "DirectionalLight" | "PointLight" | "SpotLight" => AnimNode::Target(Target::Light(users)),
                "Switch" => AnimNode::Target(Target::Switch(users)),
                // A Coordinate inside a polygon geometry: its points can be replaced (CoordinateInterpolator).
                // A Coordinate in a pick sensor's pickingGeometry: new points move what it picks with.
                "Coordinate" if pick_geometry_of(n).is_some() => {
                    let g = n.parent_element()?;
                    AnimNode::Target(Target::PickGeometry { sensors: Vec::new(), segments: pick_segments(g) })
                }
                "Coordinate" => AnimNode::Target(Target::Coordinate(self.morph_geometry(n.parent_element()?, def)?)),
                // A Text whose `string` changes: drawn from a fixed-size vertex buffer, rewritten in place.
                "Text" => {
                    let layout = self.text_layout(n).ok()?;
                    let old = self.mesh_for(n).ok()??;
                    let capacity = (layout.fill().1.len() * 2).max(2048);
                    let mut mesh = layout.fixed_mesh(capacity, old.solid);
                    mesh.label = old.label.clone();
                    let mesh = Arc::new(mesh);
                    for d in &mut self.scene.draws {
                        if Arc::ptr_eq(&d.mesh, &old) {
                            d.mesh = Arc::clone(&mesh);
                        }
                    }
                    self.meshes.insert(n.id(), Some(Arc::clone(&mesh)));
                    self.scene.morphs.push(crate::scene::Morph {
                        def: def.to_owned(),
                        vertices: mesh.vertices.clone(),
                        mesh,
                        polys: crate::geometry::Polygons::default(),
                        key: Vec::new(),
                        rows: Vec::new(),
                        points: Vec::new(),
                        generation: 0,
                    });
                    let morph = self.scene.morphs.len() as u32 - 1;
                    AnimNode::Target(Target::Text { morph, layout: Box::new(layout), capacity: capacity as u32 })
                }
                "ComposedShader" | "ProgramShader" | "PackagedShader" => {
                    let id = *self.shader_ids.get(&n.id())?;
                    AnimNode::Target(Target::Shader(self.scene.shaders[id as usize].fields.clone()))
                }
                "ShaderProgram" => AnimNode::Target(Target::Shader(self.program_fields.get(&n.id())?.clone())),
                "TextureTransform" => {
                    let (materials, fields) = self.texture_transforms.get(&n.id()).cloned()?;
                    AnimNode::Target(Target::TextureTransform { materials, fields })
                }
                "TextureTransform3D" => {
                    let (materials, fields) = self.texture_transforms_3d.get(&n.id()).cloned()?;
                    AnimNode::Target(Target::TextureTransform3D { materials, fields })
                }
                "NavigationInfo" => AnimNode::Behaviour(Behaviour::NavigationInfo),
                "PickableGroup" if self.pickable_ranges.contains_key(&n.id()) => {
                    let ranges = &self.pickable_ranges[&n.id()];
                    AnimNode::Target(Target::Pickable {
                        draws: ranges.iter().map(|&(a, b, _)| (a, b)).collect(),
                        on: ranges.first().is_none_or(|r| r.2),
                    })
                }
                // Any other node drawn under a `visible` ROUTE (Group, Shape, …).
                _ if self.visibility.contains_key(&n.id()) => {
                    AnimNode::Target(Target::Visible(self.visibility[&n.id()].clone()))
                }
                _ => return None,
            }
        };
        let id = self.scene.animation.nodes.len() as u32;
        if let AnimNode::Behaviour(Behaviour::Script { slot }) = &node {
            self.scene.scripts[*slot as usize].anim = id;
        }
        self.scene.animation.nodes.push(node);
        self.scene.animation.names.push(def.to_owned());
        self.anim_ids.insert(n.id(), id);
        Some(id)
    }

    /// Make polygon geometry `g` redrawable with new points: its mesh becomes one vertex per corner, and a
    /// [`crate::scene::Morph`] (returned) re-tessellates it. `def` names the Coordinate, for live readers.
    fn morph_geometry(&mut self, g: Node<'a, 'i>, def: &str) -> Option<u32> {
        if let Some(&m) = self.morph_ids.get(&g.id()) {
            return Some(m);
        }
        let polys = match g.name() {
            "IndexedFaceSet" => self.indexed_face_set(g).ok()?,
            "IndexedTriangleSet" | "TriangleSet" | "IndexedQuadSet" | "QuadSet" => self.triangle_family(g).ok()?,
            other => {
                self.scene.report.ignored(&format!("Coordinate events under {other}"));
                return None;
            }
        };
        let old = self.mesh_for(g).ok()??;
        // Welding merges corners that coincide, and on a moving shape that changes every frame: the vertex
        // buffer would change size. A morphing mesh keeps one vertex per corner (normals still follow
        // creaseAngle, recomputed from the new points each time).
        let mut stable = polys.tessellate_unwelded();
        (stable.solid, stable.rgba_colors, stable.label) = (old.solid, old.rgba_colors, old.label.clone());
        // Attributes were already per corner (a mesh with them is never welded).
        stable.attributes.clone_from(&old.attributes);
        let mesh = Arc::new(stable);
        for d in &mut self.scene.draws {
            if Arc::ptr_eq(&d.mesh, &old) {
                d.mesh = Arc::clone(&mesh);
            }
        }
        self.meshes.insert(g.id(), Some(Arc::clone(&mesh)));
        let points = polys.points.clone();
        self.scene.morphs.push(crate::scene::Morph {
            def: def.to_owned(),
            vertices: mesh.vertices.clone(),
            mesh,
            polys,
            key: Vec::new(),
            rows: Vec::new(),
            points,
            generation: 0,
        });
        let id = self.scene.morphs.len() as u32 - 1;
        self.morph_ids.insert(g.id(), id);
        Some(id)
    }

    fn finish(mut self) -> Scene {
        if let Some(scale) = self.geo_speed {
            self.scene.navigation.speed *= scale;
        }
        self.scene.geo = self.inline.geo;
        for (sensor, target) in std::mem::take(&mut self.sensor_targets) {
            // A Transform's users are its transform nodes; the first instance is the one watched.
            let node = self.users.get(&target).and_then(|u| u.first().copied());
            if let Some(AnimNode::Behaviour(Behaviour::Env(e))) = self.scene.animation.nodes.get_mut(sensor as usize) {
                e.kind = EnvKind::Transform { target: node };
            }
        }
        // Pick sensors: the Coordinate of their pickingGeometry (if it is an event-graph node) feeds them.
        for &(id, sensor) in &self.pick_sensors {
            let coord = elements(sensor)
                .filter(|g| g.attribute("containerField") != Some("pickTarget"))
                .flat_map(elements)
                .find(|c| c.name() == "Coordinate");
            let Some(c) = coord.and_then(|c| self.resolve(c).ok()) else { continue };
            if let Some(&cid) = self.anim_ids.get(&c.id()) {
                if let Some(AnimNode::Target(Target::PickGeometry { sensors, .. })) =
                    self.scene.animation.nodes.get_mut(cid as usize)
                {
                    sensors.push(id);
                }
            }
        }
        // Pick sensors: the pickable draws of their targets whose objectType matches.
        for (id, sensor) in std::mem::take(&mut self.pick_sensors) {
            let types: Vec<String> = sensor.field_or("objectType", vec!["ALL".to_owned()]).unwrap_or_default();
            let criterion = sensor.attribute("matchCriterion").unwrap_or("MATCH_ANY");
            let all = vec!["ALL".to_owned()];
            let mut targets: Vec<u32> = Vec::new();
            for t in elements(sensor).filter(|c| c.attribute("containerField") == Some("pickTarget")) {
                let Ok(t) = self.resolve(t) else { continue };
                for &d in self.pick_draws.get(&t.id()).into_iter().flatten() {
                    // Unpickable draws stay targets: Draw::unpickable decides at each pick, as set_pickable may change it.
                    let theirs = self.draw_pick.get(&d).map_or(&all, |(_, t)| t);
                    if crate::picking::types_match(&types, theirs, criterion) && !targets.contains(&d) {
                        targets.push(d);
                    }
                }
            }
            if let Some(AnimNode::Behaviour(Behaviour::Pick(p))) = self.scene.animation.nodes.get_mut(id as usize) {
                p.targets = targets;
            }
        }
        // RenderedTextures: the camera where its Viewpoint stands in the scene, and the draws left out.
        for (i, def, exclude) in std::mem::take(&mut self.rendered_pending) {
            let placed = def.and_then(|d| self.scene.viewpoints.iter().find(|v| v.def == d)).cloned();
            let draws: Vec<u32> =
                exclude.iter().flat_map(|n| self.pick_draws.get(n).into_iter().flatten().copied()).collect();
            let r = &mut self.scene.rendered_textures[i];
            if let Some(v) = placed {
                r.viewpoint = v;
            }
            r.exclude = draws;
        }
        // CollisionSensors: the collection whose collider each watches.
        for (i, collider) in std::mem::take(&mut self.sensor_colliders) {
            let collection = collider.and_then(|c| self.collision_collections.get(&c).copied());
            if collection.is_none() {
                self.scene.report.approximated(
                    "CollisionSensor whose CollisionCollection is no RigidBodyCollection's collider (it reports no contacts)",
                );
            }
            self.scene.collision_sensors[i].collection = collection;
        }
        // Skins with displacers or binding coordinates start posed.
        self.scene.pose_skins();
        let s = &mut self.scene;
        for (i, a) in s.animation.nodes.iter().enumerate() {
            match a {
                AnimNode::Behaviour(Behaviour::Physics { part, .. }) => {
                    use crate::physics::Part;
                    let slot = match *part {
                        Part::Body { collection, body } => {
                            &mut s.physics[collection as usize].bodies[body as usize].anim
                        }
                        Part::Joint { collection, joint } => {
                            &mut s.physics[collection as usize].joints[joint as usize].anim
                        }
                        Part::Collection { collection } => &mut s.physics[collection as usize].anim,
                    };
                    *slot = Some(i as u32);
                }
                AnimNode::Behaviour(Behaviour::CollisionSensor { index }) => {
                    s.collision_sensors[*index as usize].anim = Some(i as u32);
                }
                _ => {}
            }
        }
        let mut stats = s.report.stats;
        stats.shapes = s.draws.len();
        stats.unique_meshes = s.unique_meshes().len();
        for d in &s.draws {
            let n = d.mesh.primitive_count();
            match d.mesh.topology {
                Topology::Triangles => stats.triangles += n,
                Topology::Lines => stats.line_segments += n,
                Topology::Points => stats.points += n,
            }
        }
        stats.lights = s.lights.len();
        stats.viewpoints = s.viewpoints.len();
        stats.routes = s.animation.routes.len();
        s.report.stats = stats;
        self.scene
    }
}

/// The optional per-corner index lists of a polygon geometry.
/// 🦀 A *parameter struct*: named fields instead of a row of `&[i32]`
/// arguments, and `Default` (all empty) for geometries that have none.
#[derive(Debug, Clone, Copy, Default)]
struct Indices<'x> {
    color: &'x [i32],
    normal: &'x [i32],
    tex: &'x [i32],
}

/// The child an HAnim node holds in field `field` (by containerField, or by node name when one of `names`).
fn hanim_field<'a, 'i>(l: &Loader<'a, 'i>, n: Node<'a, 'i>, field: &str, names: &[&str]) -> Option<Node<'a, 'i>> {
    let by_field = elements(n).find(|c| c.attribute("containerField") == Some(field));
    let by_name =
        || elements(n).find(|c| c.attribute("containerField").is_none() && names.contains(&c.tag_name().name()));
    l.resolve(by_field.or_else(by_name)?).ok()
}

/// Children of an HAnim node that are not drawn where they stand: the humanoid's lists of joints, segments and
/// sites (USEs of nodes in the skeleton), its skin points, motions and displacers, a segment's `coord`.
fn hanim_skips(parent: Node<'_, '_>, c: Node<'_, '_>) -> bool {
    let p = parent.tag_name().name();
    if !p.starts_with("HAnim") {
        return false;
    }
    let field = c.attribute("containerField").unwrap_or_default();
    let name = c.tag_name().name();
    matches!(
        field,
        "joints"
            | "segments"
            | "sites"
            | "skinCoord"
            | "skinNormal"
            | "skinBindingCoords"
            | "skinBindingNormals"
            | "motions"
            | "displacers"
            | "coord"
    ) || matches!(name, "HAnimDisplacer" | "HAnimMotion" | "HAnimPose" | "Coordinate" | "CoordinateDouble" | "Normal")
        || (p == "HAnimHumanoid"
            && c.attribute("USE").is_some()
            && matches!(name, "HAnimJoint" | "HAnimSegment" | "HAnimSite")
            && !matches!(field, "skeleton" | "viewpoints"))
}

/// Extrusion's points (19775-1 13.3.5), shared with NurbsSweptSurface: `cross` (m points) placed at each of the
/// n `spine` points, row by row; and whether the spine and the cross-section are closed.
fn extrude(cross: &[Vec2], spine: &[Vec3], scale: &[Vec2], turn: &[Quat]) -> (Vec<Vec3>, bool, bool) {
    let (n, m) = (spine.len(), cross.len());
    let closed = spine[0].distance_squared(spine[n - 1]) < 1e-12;
    let cross_closed = cross[0].distance_squared(cross[m - 1]) < 1e-12;
    let around = |i: usize| -> (Vec3, Vec3) {
        match i {
            0 if closed => (spine[n - 2], spine[1]),
            _ if i == n - 1 && closed => (spine[n - 2], spine[1]),
            0 => (spine[0], spine[1]),
            _ if i == n - 1 => (spine[n - 2], spine[n - 1]),
            _ => (spine[i - 1], spine[i + 1]),
        }
    };
    let ys: Vec<Vec3> = (0..n).map(|i| around(i).1 - around(i).0).map(|v| v.normalize_or(Vec3::Y)).collect();
    // z = the normal of the plane through three neighbouring spine points; straight stretches borrow one.
    let mut zs: Vec<Option<Vec3>> = (0..n)
        .map(|i| {
            let inner = closed || (i > 0 && i + 1 < n);
            let (a, b) = around(i);
            let z = (b - spine[i]).cross(a - spine[i]);
            (inner && z.length_squared() > 1e-12 * (b - a).length_squared().powi(2)).then(|| z.normalize())
        })
        .collect();
    if let Some(first) = zs.iter().flatten().next().copied() {
        let mut last = first;
        for z in &mut zs {
            let mut v = z.unwrap_or(last);
            if v.dot(last) < 0.0 {
                v = -v;
            }
            (*z, last) = (Some(v), v);
        }
    } else {
        let z = Quat::from_rotation_arc(Vec3::Y, ys[0]) * Vec3::Z; // a straight spine: turn the default frame
        zs.fill(Some(z));
    }
    let pick = |i: usize| if scale.len() == 1 { scale[0] } else { scale.get(i).copied().unwrap_or(Vec2::ONE) };
    let spun = |i: usize| if turn.len() == 1 { turn[0] } else { turn.get(i).copied().unwrap_or(Quat::IDENTITY) };
    let mut points = Vec::with_capacity(n * m);
    for i in 0..n {
        let (y, z) = (ys[i], zs[i].expect("filled above"));
        let x = y.cross(z).normalize_or(Vec3::X);
        let frame = glam::Mat3::from_cols(x, y, x.cross(y));
        for c in cross {
            let s = pick(i);
            points.push(spine[i] + frame * (spun(i) * Vec3::new(c.x * s.x, 0.0, c.y * s.y)));
        }
    }
    (points, closed, cross_closed)
}

/// `coordIndex` → faces of non-negative indices.
fn to_faces(index: &[i32]) -> Vec<Vec<u32>> {
    geometry::split_at_minus_one(index).into_iter().map(|f| f.into_iter().map(|i| i as u32).collect()).collect()
}

/// A Transform's fields (its matrix is [`Trs::matrix`]).
fn trs_of(n: Node<'_, '_>) -> Result<Trs> {
    Ok(Trs {
        translation: n.field_or("translation", Vec3::ZERO)?,
        rotation: n.field_or("rotation", Quat::IDENTITY)?,
        scale: n.field_or("scale", Vec3::ONE)?,
        scale_orientation: n.field_or("scaleOrientation", Quat::IDENTITY)?,
        center: n.field_or("center", Vec3::ZERO)?,
    })
}

/// A glTF file by its name: `.glb`, or `.gltf` (which must carry its buffers itself).
fn is_gltf(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb") || e.eq_ignore_ascii_case("gltf"))
}

/// The bytes of a `data:[mime];base64,…` url, or `None`.
fn data_url_bytes(url: &str) -> Option<Vec<u8>> {
    let rest = url.trim().strip_prefix("data:")?;
    let (meta, payload) = rest.split_once(',')?;
    if !meta.ends_with(";base64") {
        return None;
    }
    crate::fields::base64_decode(payload)
}

/// The X3D type of a field (normal form, no `set_` / `_changed`) of node `n`, where this loader
/// knows it: a Script's own `<field>` declarations, and the outputs (`output`) of the common event
/// sources. `None` where it does not know, and then a ROUTE is not type-checked.
fn field_type(n: Node, field: &str, output: bool) -> Option<&'static str> {
    const TYPES: &[&str] = &[
        "SFBool",
        "SFInt32",
        "SFFloat",
        "SFDouble",
        "SFTime",
        "SFString",
        "SFVec2f",
        "SFVec3f",
        "SFVec4f",
        "SFVec3d",
        "SFColor",
        "SFColorRGBA",
        "SFRotation",
        "SFNode",
        "SFImage",
        "SFMatrix3f",
        "SFMatrix4f",
        "MFBool",
        "MFInt32",
        "MFFloat",
        "MFDouble",
        "MFTime",
        "MFString",
        "MFVec2f",
        "MFVec3f",
        "MFVec4f",
        "MFVec3d",
        "MFColor",
        "MFColorRGBA",
        "MFRotation",
        "MFNode",
    ];
    let name = n.tag_name().name();
    if name == "Script" {
        let f = elements(n)
            .find(|c| c.has_tag_name("field") && c.attribute("name").is_some_and(|m| field_name(m) == field))?;
        let t = f.attribute("type")?;
        return TYPES.iter().find(|k| **k == t).copied();
    }
    if !output {
        return None;
    }
    Some(match (name, field) {
        ("TimeSensor", "fraction") => "SFFloat",
        ("TimeSensor", "time" | "cycleTime" | "elapsedTime") => "SFTime",
        (_, "isActive" | "isPaused" | "isOver" | "enabled") => "SFBool",
        ("TouchSensor", "touchTime") => "SFTime",
        ("TouchSensor", "hitPoint" | "hitNormal") => "SFVec3f",
        ("ScalarInterpolator", "value") => "SFFloat",
        ("PositionInterpolator", "value") => "SFVec3f",
        ("PositionInterpolator2D", "value") => "SFVec2f",
        ("ColorInterpolator", "value") => "SFColor",
        ("OrientationInterpolator", "value") => "SFRotation",
        ("CoordinateInterpolator" | "NormalInterpolator", "value") => "MFVec3f",
        ("CoordinateInterpolator2D", "value") => "MFVec2f",
        ("BooleanToggle", "toggle") => "SFBool",
        ("MetadataBoolean", "value") => "MFBool",
        ("MetadataInteger", "value") => "MFInt32",
        ("MetadataFloat", "value") => "MFFloat",
        ("MetadataDouble", "value") => "MFDouble",
        ("MetadataString", "value") => "MFString",
        ("BooleanSequencer", "value") | ("BooleanTrigger", "triggerTrue") => "SFBool",
        ("IntegerSequencer", "value") | ("IntegerTrigger", "triggerValue") => "SFInt32",
        ("TimeTrigger", "triggerTime") => "SFTime",
        ("PlaneSensor", "translation") => "SFVec3f",
        ("CylinderSensor" | "SphereSensor", "rotation") => "SFRotation",
        ("ProximitySensor", "position") => "SFVec3f",
        ("ProximitySensor", "orientation") => "SFRotation",
        _ => return None,
    })
}

/// Whether events into `field` (normal form) of event-graph node `node` change anything. Only the node
/// kinds whose fields [`crate::access::fields_of`] lists are checked; the others take what they name.
fn route_target_takes(node: &AnimNode, field: &str) -> bool {
    use crate::runtime::Target;
    match node {
        AnimNode::Target(
            t @ (Target::Transform { .. }
            | Target::Material(_)
            | Target::Light(_)
            | Target::Switch(_)
            | Target::TextureTransform { .. }),
        ) => {
            field == "visible"
                || crate::access::fields_of(std::slice::from_ref(node), 0).iter().any(|(f, _)| *f == field)
                || (matches!(t, Target::Transform { .. })
                    && matches!(field, "addChildren" | "removeChildren" | "children"))
        }
        AnimNode::Target(Target::Sound(_)) => crate::sound::LIVE_FIELDS.iter().any(|(f, _)| *f == field),
        AnimNode::Behaviour(Behaviour::Viewpoint { .. }) => field == "bind",
        _ => true,
    }
}

/// The pick sensor whose `pickingGeometry` holds Coordinate `n` (a PointSet, LineSet or IndexedLineSet).
fn pick_geometry_of<'a, 'i>(n: Node<'a, 'i>) -> Option<Node<'a, 'i>> {
    let g = n.parent_element()?;
    let sensor = g.parent_element()?;
    (matches!(sensor.name(), "LinePickSensor" | "PointPickSensor")
        && matches!(g.name(), "PointSet" | "LineSet" | "IndexedLineSet")
        && g.attribute("containerField") != Some("pickTarget"))
    .then_some(sensor)
}

/// The point index pairs a LineSet (`vertexCount`) or IndexedLineSet (`coordIndex`, −1 ends a
/// polyline) draws; `None` for a PointSet.
fn pick_segments(g: Node) -> Option<Vec<[u32; 2]>> {
    let ints = |f: &str| -> Vec<i32> {
        g.attribute(f)
            .map(|s| s.split(|c: char| c.is_whitespace() || c == ',').filter_map(|w| w.parse().ok()).collect())
            .unwrap_or_default()
    };
    let mut out = Vec::new();
    match g.name() {
        "LineSet" => {
            let mut start = 0u32;
            for c in ints("vertexCount") {
                let c = c.max(0) as u32;
                out.extend((1..c).map(|i| [start + i - 1, start + i]));
                start += c;
            }
        }
        "IndexedLineSet" => {
            for run in ints("coordIndex").split(|&i| i < 0) {
                out.extend(run.windows(2).map(|w| [w[0] as u32, w[1] as u32]));
            }
        }
        _ => return None,
    }
    Some(out)
}
