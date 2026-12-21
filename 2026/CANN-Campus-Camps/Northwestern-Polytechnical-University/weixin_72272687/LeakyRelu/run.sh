#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source set_env.sh first}"
: "${VENDOR_DIR:?set to the installed vendors/lab_leaky directory}"
export ASCEND_CUSTOM_OPP_PATH="$VENDOR_DIR${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$VENDOR_DIR/op_api/lib:${LD_LIBRARY_PATH:-}"
g++ -std=c++17 -fPIC -shared bridge.cpp -o liblab.so \
    -I"$ASCEND_HOME_PATH/include" -I"$VENDOR_DIR/op_api/include" \
    -L"$ASCEND_HOME_PATH/lib64" -L"$VENDOR_DIR/op_api/lib" \
    -lcust_opapi -lnnopbase -lascendcl
python3 data.py gen
g++ -std=c++17 single.cpp -I"$ASCEND_HOME_PATH/include" -L. -llab -L"$ASCEND_HOME_PATH/lib64" -lascendcl -Wl,-rpath,'$ORIGIN' -o single
./single
python3 data.py check
if [[ "${1:-}" == "single" ]]; then exit 0; fi
python3 network.py
python3 data.py check
