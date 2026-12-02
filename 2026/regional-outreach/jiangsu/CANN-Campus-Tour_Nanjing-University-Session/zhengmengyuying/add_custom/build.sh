#!/bin/bash
# add_custom 算子构建入口
# 用法: bash build.sh [CANN_TOOLKIT_ROOT]
#   CANN_TOOLKIT_ROOT 可选，默认 /usr/local/Ascend/ascend-toolkit/latest

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANN_ROOT="${1:-/usr/local/Ascend/ascend-toolkit/latest}"

if [ ! -d "$CANN_ROOT" ]; then
    echo "[ERROR] CANN toolkit not found at $CANN_ROOT"
    echo "Usage: bash build.sh /path/to/ascend-toolkit/latest"
    exit 1
fi

BUILD_DIR="$SCRIPT_DIR/build"

echo "[INFO] CANN toolkit: $CANN_ROOT"
echo "[INFO] configure ..."
cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" -DCANN_ROOT="$CANN_ROOT"
echo "[INFO] build ..."
cmake --build "$BUILD_DIR" -j

echo "[INFO] done. artifacts in $BUILD_DIR"
