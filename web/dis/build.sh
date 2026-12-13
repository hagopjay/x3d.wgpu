#!/usr/bin/env bash
# Build the DIS scope page into web/dis/dist, a static site: `python3 -m http.server -d web/dis/dist`.
# Needs: rustup target add wasm32-unknown-unknown; cargo install wasm-bindgen-cli --version 0.2.130
set -euo pipefail
cd "$(dirname "$0")/../.."
# Panic messages carry source paths: keep the builder's home directory out of the published module.
export RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$HOME=/build"
cargo build -p x3d-web --target wasm32-unknown-unknown --profile web
out=web/dis/dist
rm -rf "$out" && mkdir -p "$out/scenes/dis"
wasm-bindgen --target web --no-typescript --out-dir "$out/pkg" target/wasm32-unknown-unknown/web/x3d_web.wasm
cp web/dis/index.html web/dis/app.js "$out/"
cp scenes/27_dis_scope.x3d "$out/scenes/"
cp scenes/dis/*.x3d "$out/scenes/dis/"
