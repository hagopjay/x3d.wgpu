#!/usr/bin/env bash
# Check x3d.wgpu's event model against x3d-cpp's spec models (executable readings of
# ISO/IEC 19775-1). x3d-cpp is MIT-licensed, © 2026 Ben Sandbrook: https://github.com/delta9000/x3d-cpp
#
#   conformance/spec-oracle/run.sh /path/to/x3d-cpp [spec_oracle.py run options]
#
# Defaults: every model, 4 seeds of 10 cases. Writes report.json and run.txt here.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
cpp="${1:?usage: run.sh /path/to/x3d-cpp [options]}"; shift
export X3D_UOM="${X3D_UOM:-$cpp/src/x3d_cpp_gen/data/X3dUnifiedObjectModel-4.1.xml}"
cargo build -q --release --manifest-path "$root/Cargo.toml" -p x3d-scene --example spec_run
runner="$root/target/release/examples/spec_run"
args=("$@"); [ ${#args[@]} -eq 0 ] && args=(--seeds 4 --batch 10)
cd "$cpp"
set +e
python3 scripts/spec_oracle.py run --runner "$runner" --report "$here/report.json" "${args[@]}" | tee "$here/run.txt"
status=${PIPESTATUS[0]}
python3 "$here/summary.py" "$here/run.txt"
exit "$status"
