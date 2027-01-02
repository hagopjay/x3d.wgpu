#!/usr/bin/env python3
"""Run a scene's rigid bodies in two engines, Rapier (x3d-physics) and MuJoCo, and compare them.

    cargo build --release -p x3d-physics --example trajectory
    pip install mujoco
    python3 tools/mujoco_check.py scene.x3d ... [--seconds 2] [--tolerance 0.02]

The example prints the scene's bodies as Rapier moves them and the same collection as a MuJoCo model
(x3d_physics::mjcf). This script steps that model at 1 ms and reports, per body, how far the two ever part.
It exits with 1 when a body parts by more than the tolerance (metres, and radians). A chaotic scene parts sooner or later in
any two engines; keep `--seconds` short for one.
"""

import argparse
import json
import os
import subprocess
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.environ.get("CARGO_TARGET_DIR", os.path.join(HERE, "..", "target"))


def custom(model, prefix):
    """The `custom` numbers named PREFIX:BODY, by body id."""
    out = {}
    for i in range(model.nnumeric):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_NUMERIC, i)
        if name.startswith(prefix + ":"):
            at, size = model.numeric_adr[i], model.numeric_size[i]
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name[len(prefix) + 1:])
            out[body] = model.numeric_data[at:at + size].copy()
    return out


def spin_of(model, data, body):
    """A body's angular velocity and the velocity of its centre of mass, in the world's axes."""
    motion = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, motion, 0)
    return motion[:3], motion[3:]


def turn_between(a, b):
    return 2 * np.arccos(min(1.0, abs(float(np.dot(a, b)))))


def compare(model_xml, names, frames):
    """Per body: the farthest apart in position (m) and orientation (rad)."""
    model = mujoco.MjModel.from_xml_string(model_xml)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    pushes, damps = custom(model, "push"), custom(model, "damp")
    bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in names]
    apart = {name: [0.0, 0.0] for name in names}
    mujoco.mj_forward(model, data)
    for t, rows in frames:
        while data.time < t - model.opt.timestep / 2:
            data.xfrc_applied[:] = 0
            for body, push in pushes.items():
                data.xfrc_applied[body] += push
            for body, (linear, angular) in damps.items():
                spin, velocity = spin_of(model, data, body)
                data.xfrc_applied[body] -= np.concatenate([linear * velocity, angular * spin])
            mujoco.mj_step(model, data)
        mujoco.mj_kinematics(model, data)
        for name, body, row in zip(names, bodies, rows):
            if body < 0:
                continue
            far = apart[name]
            far[0] = max(far[0], float(np.linalg.norm(data.xpos[body] - row[:3])))
            far[1] = max(far[1], turn_between(data.xquat[body], row[3:7]))
    return apart


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--tolerance", type=float, default=0.02)
    ap.add_argument("--runner", default=os.path.join(TARGET, "release", "examples", "trajectory"))
    args = ap.parse_args()
    parted = False
    for scene in args.scenes:
        run = subprocess.run([args.runner, scene, str(args.seconds)], capture_output=True, text=True, check=True)
        result = json.loads(run.stdout)
        for i, m in enumerate(result["models"]):
            frames = [(f["t"], np.array(f["collections"][i])) for f in result["motion"]]
            print(f"{scene} for {args.seconds} s")
            for name, (metres, radians) in compare(m["mjcf"], m["bodies"], frames).items():
                far = max(metres, radians) > args.tolerance
                parted |= far
                print(f"  {'PARTS' if far else 'ok   '} {name:16} {metres * 1000:9.3f} mm {np.degrees(radians):8.3f} deg")
    return parted


if __name__ == "__main__":
    sys.exit(int(main()))
