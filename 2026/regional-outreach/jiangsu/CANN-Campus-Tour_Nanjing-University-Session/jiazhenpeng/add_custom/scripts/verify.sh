#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
out="${BUILD_DIR:-$root/../build_add_custom}"
cann="${ASCEND_HOME_PATH:?Source the CANN set_env.sh first}"
vendor="${1:?Pass the installed campusadd vendor directory}"
api="$vendor/op_api"
test -f "$api/include/aclnn_add_custom.h" || { echo "Missing AddCustom header in $api/include" >&2; exit 1; }
mkdir -p "$out"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$api/lib:$cann/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
g++ -std=c++17 -O2 "$root/scripts/verify.cpp" -o "$out/verify_add" \
    -I"$api/include" -I"$cann/include" -L"$api/lib" -L"$cann/lib64" \
    -lcust_opapi -lnnopbase -lascendcl
"$out/verify_add"