#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"
cann="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.2}"
vendor="${LAB5_VENDOR_DIR:-$PWD/../opp/vendors/customize}"
if [[ ! -r "$vendor/bin/set_env.bash" || ! -r "$vendor/op_api/lib/libcust_opapi.so" ]]; then
    echo "[ERROR] Missing custom operator under $vendor" >&2
    exit 1
fi
source "$vendor/bin/set_env.bash"
set -u
export LD_LIBRARY_PATH="$vendor/op_api/lib:$cann/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p build
echo '[1/2] Building FrameworkLaunch'
g++ -std=c++17 -O2 main.cpp -o build/verify_leaky_relu \
    -I"$vendor/op_api/include" -I"$cann/include" \
    -L"$vendor/op_api/lib" -L"$cann/lib64" \
    -lcust_opapi -lnnopbase -lascendcl
echo '[2/2] Running LeakyReluCustom on NPU'
./build/verify_leaky_relu
