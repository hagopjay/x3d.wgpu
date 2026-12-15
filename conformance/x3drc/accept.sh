#!/usr/bin/env bash
# Run x3d-cpp's X3DRC 0.1 acceptance suite (MIT, © 2026 Ben Sandbrook:
# https://github.com/delta9000/x3d-cpp) against x3d.wgpu's x3drc-serve.
#
#   conformance/x3drc/accept.sh /path/to/x3d-cpp [unittest args]
#
# The suite starts the server itself (X3DRC_SERVE) and drives it with x3d-cpp's Python client,
# raw sockets, the MCP adapter and the browser console page.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cpp="${1:?usage: accept.sh /path/to/x3d-cpp [unittest args]}"; shift
cargo build -q --release --manifest-path "$root/Cargo.toml" -p x3d-rc
export X3D_UOM="${X3D_UOM:-$cpp/src/x3d_cpp_gen/data/X3dUnifiedObjectModel-4.1.xml}"
export X3DRC_SERVE="$root/target/release/x3drc-serve"
export PYTHONPATH="$cpp/adapters/x3drc/python${PYTHONPATH:+:$PYTHONPATH}"
cd "$cpp/adapters/x3drc/tests/acceptance"
python3 -m unittest test_acceptance "$@"
