#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
command -v msopgen >/dev/null || { echo "Load the CANN environment and install msopgen" >&2; exit 1; }
out=$(mktemp -d)
echo "Build directory: $out"
msopgen gen -i "$PWD/scripts/add_custom_op.json" -c "ai_core-${SOC_VERSION:-Ascend910B1}" -lan cpp -out "$out/AddCustom"
cmake -S . -B "$out/config" -DOP_PROJECT="$out/AddCustom"
cmake --build "$out/config" --target build_operator
