#!/bin/bash
# add_custom 算子构建入口
# 用法: bash build.sh [-c]   ( -c 仅清理构建产物 )
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
OUTPUT_DIR="${SCRIPT_DIR}/output"

if [ "$1" == "-c" ]; then
    rm -rf "${BUILD_DIR}" "${OUTPUT_DIR}"
    echo "Cleaned build/ and output/."
    exit 0
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake .. && make -j$(nproc)

echo "Build finished. Host library: $(find "${BUILD_DIR}" -name 'libadd_custom.so')"
