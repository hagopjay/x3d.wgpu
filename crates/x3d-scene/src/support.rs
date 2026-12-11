//! What the loader says it handles, by node name: the static column of the
//! multi-renderer audit. (The dynamic column comes from loading a real scene
//! and reading its `Report`; the two should agree, and the audit compares them.)

/// How a node is treated, by the loader's own match arms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    /// Drawn or wired up.
    Drawn,
    /// Drawn, but not exactly as X3D says.
    Approximated,
    /// Loaded without error but not drawn (metadata, prototypes).
    Silent,
    /// Counted in the loss report, not drawn.
    Skipped,
    /// Works only in a particular setting; a lone node of this kind is
    /// reported as skipped (seen by the 260-node audit, 28 Nov).
    Conditional,
}

impl Support {
    pub fn as_str(self) -> &'static str {
        match self {
            Support::Drawn => "drawn",
            Support::Approximated => "approximated",
            Support::Silent => "silent",
            Support::Skipped => "skipped",
            Support::Conditional => "conditional",
        }
    }
}

const DRAWN: &[&str] = &[
    "MovieTexture",
    "TextureProjector",
    "TextureProjectorParallel",
    "GeneratedCubeMapTexture",
    "RenderedTexture",
    "Text",
    "FontStyle",
    "Transform",
    "Group",
    "StaticGroup",
    "Switch",
    "LOD",
    "Collision",
    "Anchor",
    "Inline",
    "Shape",
    "Appearance",
    "Box",
    "Sphere",
    "Cylinder",
    "Cone",
    "IndexedFaceSet",
    "ElevationGrid",
    "Extrusion",
    "InstancedShapes",
    "IndexedLineSet",
    "LineSet",
    "PointSet",
    "TriangleSet",
    "IndexedTriangleSet",
    "QuadSet",
    "IndexedQuadSet",
    "TriangleFanSet",
    "IndexedTriangleFanSet",
    "TriangleStripSet",
    "IndexedTriangleStripSet",
    "Material",
    "UnlitMaterial",
    "PhysicalMaterial",
    "LineProperties",
    "PointProperties",
    "ImageTexture",
    "PixelTexture",
    "TextureCoordinate",
    "TextureCoordinate3D",
    "TextureCoordinate4D",
    "TextureTransform",
    "TextureTransform3D",
    "TextureTransformMatrix3D",
    "Coordinate",
    "Color",
    "ColorRGBA",
    "Normal",
    "DirectionalLight",
    "PointLight",
    "SpotLight",
    "EnvironmentLight",
    "ComposedCubeMapTexture",
    "ImageCubeMapTexture",
    "MultiTexture",
    "ClipPlane",
    "Billboard",
    "LayerSet",
    "Layer",
    "LayoutLayer",
    "LayoutGroup",
    "Layout",
    "Viewport",
    "ScreenFontStyle",
    "ViewpointGroup",
    "LoadSensor",
    "Viewpoint",
    "OrthoViewpoint",
    "NavigationInfo",
    "Background",
    "Fog",
    "LocalFog",
    "FogCoordinate",
    "TimeSensor",
    "ScalarInterpolator",
    "PositionInterpolator",
    "PositionInterpolator2D",
    "ColorInterpolator",
    "OrientationInterpolator",
    "CoordinateInterpolator",
    "CoordinateInterpolator2D",
    "NormalInterpolator",
    "IntegerSequencer",
    "BooleanSequencer",
    "SplinePositionInterpolator",
    "SplinePositionInterpolator2D",
    "SplineScalarInterpolator",
    "SquadOrientationInterpolator",
    "EaseInEaseOut",
    "Arc2D",
    "ArcClose2D",
    "Circle2D",
    "Disk2D",
    "Polyline2D",
    "Polypoint2D",
    "Rectangle2D",
    "TriangleSet2D",
    "TextureBackground",
    "BooleanFilter",
    "BooleanToggle",
    "TimeTrigger",
    "BooleanTrigger",
    "IntegerTrigger",
    "ParticleSystem",
    "GaussianSplats",
    "PointEmitter",
    "ConeEmitter",
    "ExplosionEmitter",
    "PolylineEmitter",
    "SurfaceEmitter",
    "VolumeEmitter",
    "ForcePhysicsModel",
    "WindPhysicsModel",
    "BoundedPhysicsModel",
    "ComposedShader",
    "ShaderPart",
    "ProgramShader",
    "ShaderProgram",
    "PackagedShader",
    "ROUTE",
    // Expanded into its body before loading (proto.rs).
    "ProtoInstance",
    // Read as f32 points, like Coordinate (GeoCoordinate keeps f64 for the geospatial nodes).
    "CoordinateDouble",
    "TextureProperties",
    // X3D 4.1.
    "FontLibrary",
    "InlineGeometry",
    "ScreenGroup",
    "FillProperties",
    "FloatVertexAttribute",
    "Matrix3VertexAttribute",
    "Matrix4VertexAttribute",
    // Made exact: back faces lit with the back fields; every generator mode on the GPU; every coordinate set
    // and transform per MultiTexture stage; per-vertex tangents for normal maps; traced first reflections.
    "TwoSidedMaterial",
    "TextureCoordinateGenerator",
    "MultiTextureCoordinate",
    "MultiTextureTransform",
    "Tangent",
    "AcousticProperties",
];

/// Nothing is approximated whatever the scene says. (Some fields still are, and the report names them.)
const APPROXIMATED: &[&str] = &[];

const SILENT: &[&str] =
    &["WorldInfo", "ProtoDeclare", "ExternProtoDeclare", "IMPORT", "EXPORT", "IS", "connect", "field", "fieldValue"];

/// Conditional: BooleanToggle and PositionInterpolator2D need a ROUTE;
/// the pointing-device sensors (Touch, Plane, Cylinder, Sphere), the environmental sensors
/// (Proximity, Visibility, Transform) and the keyboard sensors (Key, String) need a ROUTE from them;
/// a Script runs when its code is ECMAScript (feature `ecmascript`), Wasm or WGSL and a host runs it.
const CONDITIONAL: &[&str] = &[
    "BooleanToggle",
    "TouchSensor",
    "PlaneSensor",
    "CylinderSensor",
    "SphereSensor",
    "ProximitySensor",
    "VisibilitySensor",
    "TransformSensor",
    "KeySensor",
    "StringSensor",
    "Script",
    "PositionInterpolator2D",
];

pub fn static_support(name: &str) -> Support {
    if CONDITIONAL.contains(&name)
        || crate::picking::PICK_SENSORS.contains(&name)
        || matches!(name, "GeoTouchSensor" | "GeoProximitySensor")
        || crate::dis::DIS_NODES.contains(&name) && name != "EspduTransform"
    {
        Support::Conditional
    } else if DRAWN.contains(&name)
        || crate::follow::FOLLOWERS.contains(&name)
        || crate::nurbs::NURBS_NODES.contains(&name)
        || crate::hanim::HANIM_NODES.contains(&name)
        || crate::geo::GEO_NODES.contains(&name) && !matches!(name, "GeoMetadata" | "GeoOrigin")
        || crate::volume::VOLUME_NODES.contains(&name)
        || crate::texture3d::TEXTURE3D_NODES.contains(&name)
        || name == "PickableGroup"
        || name == "EspduTransform"
        || crate::sound::is_sound_node(name)
        || crate::physics::PHYSICS_NODES.contains(&name)
        || name.starts_with("CAD") && matches!(name, "CADAssembly" | "CADLayer" | "CADPart" | "CADFace")
    {
        Support::Drawn
    } else if APPROXIMATED.contains(&name) {
        Support::Approximated
    } else if SILENT.contains(&name) || name.starts_with("Metadata") || matches!(name, "GeoMetadata" | "GeoOrigin") {
        // Metadata carries data, no picture (some of it is read: S8 `sync`, glTF material extensions).
        Support::Silent
    } else {
        Support::Skipped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes() {
        assert_eq!(static_support("Box"), Support::Drawn);
        assert_eq!(static_support("Billboard"), Support::Drawn);
        assert_eq!(static_support("WorldInfo"), Support::Silent);
        assert_eq!(static_support("Text"), Support::Drawn);
        assert_eq!(static_support("ScreenFontStyle"), Support::Drawn);
        assert_eq!(static_support("Inline3D"), Support::Skipped);
        assert_eq!(static_support("CADPart"), Support::Drawn);
        assert_eq!(static_support("PositionDamper"), Support::Drawn);
        assert_eq!(static_support("CoordinateChaser"), Support::Drawn);
        for handled in ["ProtoInstance", "CoordinateDouble", "TextureProperties"] {
            assert_eq!(static_support(handled), Support::Drawn, "{handled}");
        }
        for exact in [
            "TwoSidedMaterial",
            "TextureCoordinateGenerator",
            "MultiTextureCoordinate",
            "MultiTextureTransform",
            "Tangent",
            "AcousticProperties",
        ] {
            assert_eq!(static_support(exact), Support::Drawn, "{exact}");
        }
        assert_eq!(static_support("EspduTransform"), Support::Drawn);
        assert_eq!(static_support("SignalPdu"), Support::Conditional);
    }
}
