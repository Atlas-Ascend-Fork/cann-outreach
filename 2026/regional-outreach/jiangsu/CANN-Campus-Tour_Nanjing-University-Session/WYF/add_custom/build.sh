#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
SOC_VERSION="${SOC_VERSION:-Ascend310B}"
BUILD_TYPE="${BUILD_TYPE:-Release}"

if [ ! -f "${SCRIPT_DIR}/CMakeLists.txt" ]; then
    echo "ERROR: CMakeLists.txt not found in ${SCRIPT_DIR}" >&2
    exit 1
fi

mkdir -p "${BUILD_DIR}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DSOC_VERSION="${SOC_VERSION}"

cmake --build "${BUILD_DIR}" --config "${BUILD_TYPE}" -j

echo "Build finished."
echo "Artifacts are under: ${BUILD_DIR}/output"