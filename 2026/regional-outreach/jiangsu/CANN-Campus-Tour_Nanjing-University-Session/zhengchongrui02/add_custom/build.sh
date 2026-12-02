#!/bin/bash
# build.sh -- build the add_custom operator
# Usage: ./build.sh [SOC_VERSION]
#   SOC_VERSION: Ascend910B1, Ascend310B1, ... (default Ascend910B1)

set -e

SOC_VERSION=${1:-${ASCEND_SOC_VERSION:-Ascend910B1}}
CUR_DIR=$(dirname "$(readlink -f "$0")")

# locate CANN toolkit
if [ -z "$ASCEND_HOME_PATH" ]; then
    ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi
if [ ! -d "$ASCEND_HOME_PATH" ]; then
    echo "ERROR: CANN toolkit not found at $ASCEND_HOME_PATH" >&2
    echo "Set ASCEND_HOME_PATH to your toolkit install path and retry." >&2
    exit 1
fi
export ASCEND_HOME_PATH
export ASCEND_SOC_VERSION=$SOC_VERSION

echo "=== building add_custom, SoC: $SOC_VERSION ==="

BUILD_DIR=$CUR_DIR/build
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

cmake -B "$BUILD_DIR" \
    -DASCEND_SOC_VERSION=$SOC_VERSION \
    -DASCEND_CANN_PACKAGE_PATH=$ASCEND_HOME_PATH \
    .
cmake --build "$BUILD_DIR" -j$(nproc)

echo "=== build done ==="
