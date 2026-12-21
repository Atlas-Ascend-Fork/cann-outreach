#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source set_env.sh first}"
if [[ "${USE_CMAKE:-0}" == 0 ]]; then
    mkdir -p build
    bisheng -x asc --npu-arch=dav-2201 main.asc -o build/run_lab -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -lstdc++
else
cmake -S . -B build -DSOC_VERSION="${SOC_VERSION:-Ascend910B3}"
cmake --build build -j4
fi
python3 data.py gen
./build/run_lab
python3 data.py check
