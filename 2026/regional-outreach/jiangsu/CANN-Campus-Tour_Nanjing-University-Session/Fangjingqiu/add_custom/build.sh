#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")" && pwd)"
SOC="${1:-Ascend910B1}"
command -v msopgen >/dev/null || { echo 'Source CANN set_env.sh and install/enable msopgen first.' >&2; exit 1; }
if [[ "$SOC" != Ascend910B* ]]; then echo 'This host registration targets Ascend910B; adapt AddConfig before using another family.' >&2; exit 1; fi
OUT="$(mktemp -d "$ROOT/add_custom_build_XXXXXXXX")"
msopgen gen -i "$ROOT/scripts/add_custom.json" -f aclnn -c "ai_core-$SOC" -lan cpp -out "$OUT/project"
cp "$ROOT/op_host/add_custom.cpp" "$ROOT/op_host/add_custom_tiling.h" "$OUT/project/op_host/"
cp "$ROOT/op_kernel/add_custom.cpp" "$OUT/project/op_kernel/"
cd "$OUT/project"
bash build.sh
echo "Generated project and build artifacts: $OUT/project"
