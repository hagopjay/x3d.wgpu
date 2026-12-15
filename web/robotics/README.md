# Robotics hub demo

One Franka Panda URDF becomes one X3D hub file. Two engines draw that file side by side, a fault-injected ROS `sensor_msgs/JointState` stream drives it, and the same model is exported as a UsdPhysics articulation.

```sh
web/robotics/build.sh                       # wasm + bake + page into web/robotics/dist
python3 -m http.server -d web/robotics/dist # then open http://localhost:8000
```

`USD_PYTHON=/path/to/python` (with `pip install usd-core`) adds the independent USD witness. Without it, the page marks the USD checks as not run.

## What the page shows

- **Engine A**: x3d.wgpu compiled to WebAssembly (WebGPU, with a WebGL2 fallback). It loads `hub.x3d` unchanged, plus one cube and two floor pads added as X3D. It is posed every frame through the hub's `sync` handles (`set_trs`). Torque heat goes through `set_materials`, and the collision x-ray through `set_field whichChoice`.
- **Engine B**: a WebGL2 renderer. It reads the robot's kinematics from `hub.x3d` metadata (`x3dhub.js`, no URDF) and draws GGX shading, PCF shadows, a planar floor reflection, HDR bloom and the analysis layers: limit arcs, TCP trail, manipulability ellipsoid, centre of mass, inertia ellipsoids, collision x-ray, a 24k-sample reach cloud and the ROS twin. Every frame the page compares B's TCP with the Rust FK computed from the URDF.
- **Panels**: a live joint table (position against hard and soft limits, speed against the velocity limit, holding torque against the effort limit); a Rosetta panel showing URDF ⇄ X3D ⇄ USD for any joint (click a link); the witness ledger; the adapter's verdict on every message; and an Omniverse/Isaac mapping table.

## Files the bake writes (`dist/data`)

| file | what |
|---|---|
| `hub.x3d` | the X3D hub (≈110 KB; meshes referenced) |
| `robot.usda` | UsdPhysics stage with inlined meshes |
| `roundtrip.urdf` | URDF regenerated from `hub.x3d` alone |
| `trajectory.json` | pick-and-place plan (IK), per-sample statics, Jacobian ellipsoid, ROS stream verdicts |
| `reach.bin` | reachability samples: x y z manipulability (f32) |
| `analysis.json` | tables, Rosetta snippets, ledger |
| `usd_witness.json` | the usd-core checks |

Not verified here: an Isaac Sim / Omniverse import (needs an RTX host), the `PhysxMimicJointAPI` attributes, and the r2r ROS 2 adapter (needs a ROS install).

Panda meshes and description: [frankaemika/franka_description](https://github.com/frankaemika/franka_description), Apache-2.0 (see `assets/franka_description/LICENSE` and `NOTICE`). The visuals were split by material into GLB parts and the xacro expanded to `assets/panda.urdf`.
