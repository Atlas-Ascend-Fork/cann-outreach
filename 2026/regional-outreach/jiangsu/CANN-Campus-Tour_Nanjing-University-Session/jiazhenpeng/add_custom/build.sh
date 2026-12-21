#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
cann="${ASCEND_HOME_PATH:?Source the CANN set_env.sh first}"
out="${BUILD_DIR:-$root/../build_add_custom}"
cmake -S "$root" -B "$out" -DASCEND_CANN_PACKAGE_PATH="$cann"
cmake --build "$out" --target binary -j "${JOBS:-4}"
cmake --build "$out" --target package -j "${JOBS:-4}"
find "$out" -maxdepth 1 -name '*.run' -print