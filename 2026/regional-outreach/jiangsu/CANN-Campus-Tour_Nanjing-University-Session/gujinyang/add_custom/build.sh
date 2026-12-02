#!/bin/bash
# ---------------------------------------------------------------------------
# build.sh - build the add_custom operator
#
# Usage:
#   ./build.sh                      # build with default ASCEND_HOME
#   ./build.sh <ascend_home_path>   # build with a specified toolkit path
# ---------------------------------------------------------------------------
set -e

# Ascend toolkit path: argument > environment > default
BUILD_DIR=build_out
if [ -n "$1" ]; then
    ASCEND_HOME_PATH="$1"
elif [ -z "$ASCEND_HOME_PATH" ]; then
    ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi

echo "[add_custom] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

# ---------------------------------------------------------------------------
# Clean previous build output
# ---------------------------------------------------------------------------
if [ -d "${BUILD_DIR}" ]; then
    echo "[add_custom] Remove previous build directory: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
fi
mkdir -p "${BUILD_DIR}"

# ---------------------------------------------------------------------------
# CMake configure & build
# ---------------------------------------------------------------------------
cd "$(dirname "$0")"

cmake -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_HOME="${ASCEND_HOME_PATH}"

cmake --build "${BUILD_DIR}" -j8

# ---------------------------------------------------------------------------
# Copy the operator json to the output directory
# ---------------------------------------------------------------------------
cp -f scripts/add_custom.json "${BUILD_DIR}/"

echo "[add_custom] Build finished. Output is in ./${BUILD_DIR}"
