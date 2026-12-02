#!/usr/bin/env bash
set -euo pipefail

: "${ASCEND_OPP_PATH:?Load the CANN environment with set_env.sh first}"
cann_dir="${ASCEND_HOME_PATH:-$(dirname -- "$ASCEND_OPP_PATH")}"
vendor_api="$ASCEND_OPP_PATH/vendors/camp_relu/op_api"
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${1:-${project_dir}-build}"
mkdir -p -- "$build_dir"

"${CXX:-c++}" -std=c++17 -O2 "$project_dir/scripts/verify_relu.cpp" \
    -I"$cann_dir/include" -I"$vendor_api/include" -L"$cann_dir/lib64" \
    -lnnopbase -lacl_rt -ldl -o "$build_dir/verify_relu"

export LD_LIBRARY_PATH="$vendor_api/lib:$cann_dir/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$build_dir/verify_relu" "$vendor_api/lib/libcust_opapi.so"
