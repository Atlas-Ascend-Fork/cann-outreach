#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_TYPE="${1:-Release}"
BUILD_DIR="${SCRIPT_DIR}/build"

if [[ -z "${ASCEND_TOOLKIT_HOME:-}" ]]; then
    if [[ -z "${ASCEND_HOME:-}" ]]; then
        echo "ERROR: source the CANN set_env.sh before building." >&2
        exit 1
    fi
    export ASCEND_TOOLKIT_HOME="${ASCEND_HOME}"
fi

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DCMAKE_INSTALL_PREFIX="${BUILD_DIR}/output"
cmake --build "${BUILD_DIR}" -j
