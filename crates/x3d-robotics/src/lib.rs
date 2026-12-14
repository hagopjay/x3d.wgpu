//! # x3d-robotics
//!
//! A transport-neutral robotics bridge for the `x3d.wgpu` scene stack:
//!
//! ```text
//! URDF ──parse/validate──▶ RobotModel ──FK──▶ link transforms
//!                              │                     │
//! ROS 2 JointState ──adapter──▶ Pose ──update────────┘
//!                                                    │
//!                          X3D 4.1 / x3d-scene::Scene┴──▶ x3d-render or another host
//! ```
//!
//! The crate deliberately separates source semantics, pose/kinematics, transport,
//! renderer presentation, and asset resolution. The default build has no ROS, GPU,
//! or network dependency. An optional `ros2-r2r` feature subscribes to the real
//! `sensor_msgs/msg/JointState` type; your application still owns its ROS pump and
//! render loop.
//!
//! ## Quick start
//!
//! ```no_run
//! use x3d_robotics::{JointState, JointStateAdapter, Pose, RobotModel, X3dExportOptions};
//!
//! let model = RobotModel::from_path("robot.urdf")?;
//! let mut live = model.instantiate(X3dExportOptions::default())?;
//! let mut joint_states = JointStateAdapter::default();
//!
//! joint_states.ingest(JointState {
//!     stamp_ns: 1_000_000_000,
//!     frame_id: "base_link".into(),
//!     name: vec!["shoulder".into(), "elbow".into()],
//!     position: vec![0.45, -0.8],
//!     velocity: vec![],
//!     effort: vec![],
//! }, &model)?;
//! live.apply_joint_state(&joint_states)?;
//!
//! // Pass this scene to x3d_render::Renderer::set_scene, or use the static X3D export.
//! let x3d_scene = live.scene();
//! let transforms = model.forward(&Pose::default())?;
//! println!("{} links; {} visible draws", transforms.len(), x3d_scene.draws.len());
//! # Ok::<(), x3d_robotics::BridgeError>(())
//! ```
//!
//! `RobotModel::to_x3d` emits a portable X3D XML scene. `RobotModel::instantiate`
//! parses a live scene once, then updates named joint transform nodes in-place on
//! later state messages. Mesh/texture payloads can stay as external URIs or be
//! embedded through an [`AssetResolver`]. See the crate README for the supported
//! URDF subset, axis conventions, optional ROS setup, and deliberate limits.

pub mod assets;
pub mod dynamics;
pub mod error;
pub mod joint_state;
pub mod kinematics;
pub mod model;
#[cfg(feature = "ros2-r2r")]
pub mod ros2;
pub mod urdf;
mod urdf_write;
pub mod usd;
pub mod x3d;
mod x3d_read;

pub use assets::{AssetResolver, FileAssetResolver, MemoryAssetResolver};
pub use error::{BridgeError, Result};
pub use joint_state::{
    IngestReport, JointState, JointStateAdapter, JointStateConfig, StaleMessagePolicy, StampedPose, UnknownJointPolicy,
};
pub use kinematics::JointLimitPolicy;
pub use model::{
    Collision, Geometry, InertiaTensor, Inertial, Joint, JointDynamics, JointKind, JointLimit, Link, Mimic, Pose,
    RobotModel, SafetyController, Transform3, UrdfMaterial, Visual,
};
#[cfg(feature = "ros2-r2r")]
pub use ros2::R2rJointStateSource;
pub use x3d::{
    AssetMode, CameraMode, CoordinateFrame, RobotInstance, RobotStyle, StudioLight, SurfaceStyle, X3dExportOptions,
};
