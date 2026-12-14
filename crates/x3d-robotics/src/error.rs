use std::path::PathBuf;

/// Errors from parsing, kinematics, asset resolution, or scene conversion.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BridgeError {
    #[error("invalid URDF/XML: {0}")]
    Xml(#[from] roxmltree::Error),

    #[error("invalid robot model at {path}: {message}")]
    Model { path: String, message: String },

    #[error("joint `{joint}` has unsupported kinematics `{kind}`")]
    UnsupportedJoint { joint: String, kind: String },

    #[error("joint-state invariant: {0}")]
    State(String),

    #[error("asset `{uri}`: {message}")]
    Asset { uri: String, message: String },

    #[error("cannot read {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("X3D scene conversion failed: {0}")]
    X3d(#[from] x3d_scene::Error),

    #[error("ROS 2 transport: {0}")]
    RosTransport(String),
}

impl BridgeError {
    pub(crate) fn model(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Model { path: path.into(), message: message.into() }
    }

    pub(crate) fn asset(uri: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Asset { uri: uri.into(), message: message.into() }
    }
}

pub type Result<T, E = BridgeError> = std::result::Result<T, E>;
