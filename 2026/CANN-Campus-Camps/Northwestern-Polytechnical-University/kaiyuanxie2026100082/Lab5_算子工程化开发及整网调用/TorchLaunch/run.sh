#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"
root=$(dirname "$PWD")
vendor="${LAB5_VENDOR_DIR:-$root/opp/vendors/customize}"
cann="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.2}"
source "$vendor/bin/set_env.bash"
export LD_LIBRARY_PATH="$vendor/op_api/lib:$cann/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p build
g++ -std=c++17 -O2 -fPIC -shared bridge.cpp -o build/libbridge.so \
    -I"$vendor/op_api/include" -I"$cann/include" \
    -L"$vendor/op_api/lib" -L"$cann/lib64" -lcust_opapi -lnnopbase -lascendcl
python3 verify.py
python3 network.py
