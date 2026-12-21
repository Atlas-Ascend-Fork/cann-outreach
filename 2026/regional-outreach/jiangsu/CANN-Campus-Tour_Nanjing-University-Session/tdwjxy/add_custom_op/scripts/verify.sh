#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source CANN set_env.sh first}"
: "${OP_API_DIR:?set OP_API_DIR to the installed vendor op_api directory}"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/test"; rmdir "$tmp"' EXIT
g++ -std=c++17 add_custom_test.cpp -I"$ASCEND_HOME_PATH/include" -I"$OP_API_DIR/include" \
    -L"$OP_API_DIR/lib" -L"$ASCEND_HOME_PATH/lib64" -lcust_opapi -lnnopbase -lascendcl -o "$tmp/test"
export LD_LIBRARY_PATH="$OP_API_DIR/lib:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"
"$tmp/test"
