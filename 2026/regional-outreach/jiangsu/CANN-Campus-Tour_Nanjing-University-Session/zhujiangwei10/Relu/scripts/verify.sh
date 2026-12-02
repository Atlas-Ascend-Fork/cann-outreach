#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: bash scripts/verify.sh <installed_vendor_directory> [device_id]" >&2
    exit 2
fi

: "${ASCEND_HOME_PATH:?Source the CANN set_env.sh before verifying}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
vendor_dir=$(cd -- "$1" && pwd)
device_id=${2:-0}
api_include="$vendor_dir/op_api/include"
api_library="$vendor_dir/op_api/lib/libcust_opapi.so"

if [[ ! -r "$api_include/aclnn_relu.h" || ! -r "$api_library" ]]; then
    echo "Relu headers or library missing from $vendor_dir/op_api" >&2
    exit 1
fi

export ASCEND_CUSTOM_OPP_PATH="$vendor_dir${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$vendor_dir/op_api/lib:$ASCEND_HOME_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

verify_dir=$(mktemp -d)
trap 'rm -rf -- "$verify_dir"' EXIT
cd -- "$verify_dir"

"${CXX:-c++}" -std=c++17 -O2 "$script_dir/verify_relu.cpp" \
    -I"$api_include" -I"$ASCEND_HOME_PATH/include" \
    -L"$ASCEND_HOME_PATH/lib64" -lnnopbase -lacl_rt -ldl \
    -o "$verify_dir/verify_relu"

"$verify_dir/verify_relu" "$api_library" "$device_id"
