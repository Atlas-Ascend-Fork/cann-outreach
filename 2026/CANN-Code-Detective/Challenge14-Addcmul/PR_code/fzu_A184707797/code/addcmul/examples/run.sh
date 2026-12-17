#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${ASCEND_HOME_PATH:?source the CANN set_env.sh first}"
export ASCEND_CUSTOM_OPP_PATH="$ROOT/build/packages/vendors/addcmul_custom${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$ROOT/build/packages/vendors/addcmul_custom/op_api/lib:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"
cmake -S "$ROOT/examples" -B "$ROOT/examples/build"
cmake --build "$ROOT/examples/build" --parallel "${CANNJUDGE_COMPILE_JOBS:-4}"
run_case() {
    local name="$1" dtype="$2" value="$3" rows="$4" cols="$5"
    local data_dir="$ROOT/samples/build/$name"
    python3 "$ROOT/samples/sample.py" generate --case "$name" --directory "$data_dir"
    "$ROOT/examples/build/sample" "$data_dir" "${DEVICE_ID:-0}" "$dtype" "$value" "$rows" "$cols"
    python3 "$ROOT/samples/sample.py" verify --case "$name" --directory "$data_dir"
}

run_case fp32 float32 0.5 8 2048
run_case fp16 float16 -0.1 8 2048
run_case fp16-tail float16 -0.1 3 43
