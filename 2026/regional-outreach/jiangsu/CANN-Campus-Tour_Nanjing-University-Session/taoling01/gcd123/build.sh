#!/bin/bash
# gcd123 算子构建入口
# 用法: ./build.sh [Debug|Release]   (默认 Release)

set -e

BUILD_TYPE=${1:-Release}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
echo "=== Building gcd123 operator (${BUILD_TYPE}) ==="

if ! command -v cmake >/dev/null 2>&1; then
    echo "ERROR: cmake not found, please install cmake first."
    exit 1
fi

# 依赖 CANN 环境变量（ASCEND_HOME_PATH 等），如未设置则尝试加载默认环境
if [ -z "${ASCEND_HOME_PATH}" ] && [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    echo "Loading default CANN environment: /usr/local/Ascend/ascend-toolkit/set_env.sh"
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=${BUILD_TYPE}
cmake --build "${BUILD_DIR}" -j8

echo "=== Build finished ==="
echo "Artifacts are under: ${BUILD_DIR}"
