#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 1 ]; then
  echo "Usage: bash build.sh Ascend910B1" >&2
  exit 2
fi
soc="$1"
root="$(cd "$(dirname "$0")" && pwd)"
toolkit="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
if [ ! -f "$toolkit/bin/setenv.bash" ]; then
  echo "CANN toolkit not found: $toolkit" >&2
  exit 1
fi
source "$toolkit/bin/setenv.bash"
if ! command -v msopgen >/dev/null 2>&1; then
  echo "msopgen is not on PATH; install MindStudio operator tools" >&2
  exit 1
fi
generated="$root/build_generated/AddCustom"
if [ ! -f "$generated/build.sh" ]; then
  mkdir -p "$root/build_generated"
  msopgen gen -i "$root/AddCustom.json" -c "ai_core-$soc" -lan cpp -out "$generated"
fi
cp "$root/op_host/add_custom.cpp" "$root/op_host/add_custom_tiling.h" "$generated/op_host/"
cp "$root/op_kernel/add_custom.cpp" "$generated/op_kernel/"
cd "$generated"
bash build.sh
echo "Build output: $generated/build_out"
