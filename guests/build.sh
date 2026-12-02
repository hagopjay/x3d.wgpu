#!/usr/bin/env bash
# Build the Wasm Script guests and copy them to the test fixtures.
set -euo pipefail
cd "$(dirname "$0")/boids"
cargo build --release --target wasm32-unknown-unknown --quiet
mkdir -p ../../crates/x3d-scene/tests/fixtures
cp target/wasm32-unknown-unknown/release/x3d_guest_boids.wasm ../../crates/x3d-scene/tests/fixtures/boids.wasm
ls -l ../../crates/x3d-scene/tests/fixtures/boids.wasm
