# x3d-robotics

A workspace-integrated, transport-neutral URDF bridge for `x3d.wgpu`. It parses a validated robot tree, computes scalar-joint forward kinematics, converts visuals to X3D 4.1, and can construct an `x3d_scene::Scene` whose joint transforms are updated in place. An optional ROS 2 adapter consumes real `sensor_msgs/msg/JointState` messages through `r2r`.

The core crate has **no GPU, ROS, or implicit network dependency**. It intentionally keeps these seams separate:

```text
URDF ──▶ RobotModel ──▶ Pose / forward kinematics ──▶ X3D or x3d_scene::Scene
                         ▲                                  │
ROS 2 JointState ──▶ JointStateAdapter ─────────────────────┘
                 (optional r2r transport at the edge)
```

The public model and semantic metadata are renderer-independent to leave room for USD, Omniverse, and Isaac Sim adapters. This crate does not implement those exporters.

## Core use

```rust,no_run
use x3d_robotics::{
    JointState, JointStateAdapter, Pose, RobotModel, RobotStyle, X3dExportOptions,
};

let model = RobotModel::from_path("robot.urdf")?;
let options = X3dExportOptions {
    style: RobotStyle::studio(),
    ..X3dExportOptions::default()
};

// Portable X3D XML (mesh/texture URIs remain references by default).
let xml = model.to_x3d(&model.home_pose(), &options)?;
std::fs::write("robot.x3d", xml)?;

// Or parse once into the project's pure-Rust scene representation.
let mut live = model.instantiate(options)?;
let mut states = JointStateAdapter::default();
states.ingest(JointState {
    stamp_ns: 1_000_000_000,
    frame_id: "base_link".into(),
    name: vec!["shoulder".into(), "elbow".into()],
    position: vec![0.45, -0.8],
    velocity: vec![],
    effort: vec![],
}, &model)?;
live.apply_joint_state(&states)?;

// `live.scene()` is an x3d_scene::Scene; the host owns its window and renderer.
# Ok::<(), x3d_robotics::BridgeError>(())
```

`RobotInstance::set_pose` validates and updates named X3D transform nodes in place, then refreshes the scene's world matrices and draw transforms. It does not rebuild meshes or reparse XML. A host with an `x3d-render::Renderer` can upload once with `renderer.set_scene(live.scene())`; after a pose change it can cheaply refresh transform uniforms with `renderer.update(live.scene(), &x3d_scene::runtime::Changes { transforms: true, ..Default::default() })`.

## ROS 2 adapter

Enable `ros2-r2r` to build the optional RCL-backed subscriber and example:

```sh
# In a sourced ROS 2 installation (r2r needs ROS/RCL development files and libclang):
export IDL_PACKAGE_FILTER="builtin_interfaces;std_msgs;sensor_msgs"
cargo check -p x3d-robotics --features ros2-r2r
cargo run -p x3d-robotics --features ros2-r2r \
  --example ros2_joint_states -- path/to/robot.urdf /joint_states
```

The example is a transport-to-scene pump, not a bundled windowed viewer. It resolves common `AMENT_PREFIX_PATH` package-share locations and retains the live `RobotInstance` for a host renderer. Applications that need a different package index can register roots on `FileAssetResolver` or implement `AssetResolver`.

`R2rJointStateSource::spin_once` returns the bounded queue of samples; `poll_latest` drops intermediate queued samples and returns only the freshest one. The adapter uses the ROS sensor-data QoS profile. It calls `Node::spin_once` from the host pump; the robotics crate does not create a render thread or a ROS executor thread. The default feature set remains buildable without a ROS installation.

This is an **RCL/r2r adapter**, not a pure-Rust DDS client. It is deliberately optional so the data model and renderer stay usable on machines without ROS installed.

## Assets

`AssetResolver` is the only bridge between a URDF URI and its bytes. The crate never fetches a URL implicitly.

- `FileAssetResolver` handles relative paths, `file://`, and explicitly registered `package://` roots.
- `MemoryAssetResolver` is useful for embedded assets, applications, and tests.
- `AssetMode::Reference` retains URIs in X3D. Paths are interpreted by the consuming viewer relative to the exported scene; a `package://` URI may need rewriting for a non-ROS viewer.
- `AssetMode::InlineData` reads assets through a resolver and embeds supported mesh/texture data URLs. It is the appropriate mode for an in-memory live scene when the URDF contains visual meshes or textures.

The bridge emits supported visual mesh types accepted by this workspace's `x3d-scene` reader (OBJ, STL, PLY, and GLB where the `gltf` feature is enabled) plus PNG, JPEG, and GIF textures. Embedded payloads are bounded by `max_embedded_asset_bytes`. Textures use the X3D `ImageTexture` representation. Collision geometry and inertial records are retained in `RobotModel` for later physics/simulator adapters, but the X3D visual exporter currently draws only `<visual>` geometry.

## Visual styling and coordinates

`RobotStyle::studio()` is the default high-contrast stage: URDF colors are preserved, unmaterialed links receive stable palette colors, material overrides are available by source name, and the export includes a fitted viewpoint, soft key/fill lighting, floor/grid, and joint-axis glyphs. `RobotStyle::minimal()` removes the stage and glyphs; `RobotStyle::diagnostic()` also draws link frames.

`CoordinateFrame::UrdfZUpToX3dYUp` is the default. It rotates the robot root so URDF +Z maps to X3D +Y. Set `CoordinateFrame::Identity` for a model already authored in the intended X3D frame. Units remain metres and radians in the semantic model.

X3D output preserves stable metadata (`robot.schema`, `robot.name`, link and joint names, and USD-style prim paths) without coupling kinematics to renderer node IDs. This metadata is an extension seam, not a claim of current USD serialization.

## URDF support boundary

Supported input includes one connected rooted `<robot>` tree; link visuals/collisions and inertials; box, sphere, cylinder, and mesh geometry; origins (fixed-axis roll-pitch-yaw), axes, RGBA materials and texture URIs; fixed, revolute, continuous, and prismatic scalar motion; scalar limits; and `<mimic>` relationships.

Planar/floating and unknown joint types are retained during parsing for inspection but rejected by scalar FK and X3D export. Other deliberate boundaries: expand xacro before parsing; transmissions, ros2_control, Gazebo extensions, plugin configuration, and arbitrary URDF extensions are not interpreted. Mimic values are computed from their source joint. ROS JointState updates are validated atomically, default to partial-update/hold-last behavior, ignore unknown names by default, reject stale non-zero timestamps by default, and use a configurable joint-limit policy.

## Workspace checks

```sh
cargo check -p x3d-robotics
cargo test -p x3d-robotics
cargo clippy -p x3d-robotics --all-targets -- -D warnings
```
