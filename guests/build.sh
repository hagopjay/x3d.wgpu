#!/usr/bin/env bash
# Build the Wasm Script guests and copy them to the test fixtures.
# (guests/boids-js is the same boids in JavaScript on the same ABI; it needs no build.)
set -euo pipefail
cd "$(dirname "$0")/boids"
remap="--remap-path-prefix=$HOME=~ --remap-path-prefix=$(cd ../.. && pwd)=x3d.wgpu"
RUSTFLAGS="$remap" cargo build --release --target wasm32-unknown-unknown --quiet
mkdir -p ../../crates/x3d-scene/tests/fixtures
cp target/wasm32-unknown-unknown/release/x3d_guest_boids.wasm ../../crates/x3d-scene/tests/fixtures/boids.wasm
ls -l ../../crates/x3d-scene/tests/fixtures/boids.wasm

# Trait guests (see /traits): one wasm per trait, plus the mutant the pack must fail.
cd ../traits
for spec in "damageable damageable" "damageable,mutant damageable-mutant" "grabbable grabbable"; do
  set -- $spec
  RUSTFLAGS="$remap" cargo build --release --target wasm32-unknown-unknown --quiet --features "$1"
  cp target/wasm32-unknown-unknown/release/x3d_guest_traits.wasm "../../traits/$2.wasm"
done
ls -l ../../traits/*.wasm
