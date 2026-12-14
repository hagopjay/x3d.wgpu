#!/usr/bin/env bash
# Build the robotics hub demo into web/robotics/dist, a static site:
#   python3 -m http.server -d web/robotics/dist
# Needs: rustup target add wasm32-unknown-unknown; cargo install wasm-bindgen-cli --version 0.2.130
# Optional: python3 with usd-core (pip install usd-core) for the independent USD witness;
#   set USD_PYTHON=/path/to/python to pick the interpreter.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$HOME=/build"
out=web/robotics/dist
rm -rf "$out" && mkdir -p "$out/data"

# 1. x3d.wgpu for the browser (WebGPU, with wgpu's WebGL2 fallback).
cargo build -p x3d-web --target wasm32-unknown-unknown --profile web
wasm-bindgen --target web --no-typescript --out-dir "$out/pkg" target/wasm32-unknown-unknown/web/x3d_web.wasm

# 2. Bake: one URDF → hub.x3d, robot.usda, roundtrip.urdf, trajectory, reachability, ledger.
cp -R web/robotics/assets/franka_description "$out/data/"
cp web/robotics/assets/panda.urdf "$out/data/"
cargo run --release -p x3d-robotics --example robot_hub -- \
  "$out/data/panda.urdf" "franka_description=$out/data/franka_description" "$out/data"

# 3. Independent USD witness (skipped when usd-core is not installed).
py="${USD_PYTHON:-python3}"
if "$py" -c "import pxr" 2>/dev/null; then
  "$py" -I web/robotics/tools/usd_witness.py "$out/data"
else
  echo "usd-core not found: skipping the USD witness (pip install usd-core)"
fi

# 4. The page.
cp web/robotics/index.html web/robotics/style.css web/robotics/*.js "$out/"
ls -l "$out" "$out/data"
