#!/bin/bash
# gcd123 自定义算子编译脚本（供 build.sh / CMakeLists.txt 调用）
# 依赖 CANN 环境：请先 source CANN 的 set_env.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_DIR="$(dirname "${SCRIPT_DIR}")"
BUILD_DIR="${PROJ_DIR}/build"
BUILD_OUT="${BUILD_DIR}/out"

# 若环境变量未设置，尝试加载默认 CANN 安装路径
if [ -z "${ASCEND_HOME_PATH}" ]; then
    for p in /usr/local/Ascend/ascend-toolkit/latest \
             /usr/local/Ascend/ascend-toolkit/set_env.sh; do
        if [ -d "${p}" ]; then
            export ASCEND_HOME_PATH="${p}"
            break
        elif [ -f "${p}" ]; then
            source "${p}"
            break
        fi
    done
fi

if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "ERROR: ASCEND_HOME_PATH is not set. Please source CANN set_env.sh first."
    exit 1
fi

mkdir -p "${BUILD_OUT}"

echo "=== [1/3] Compiling op_host ==="
# 使用 CANN 自定义算子标准编译流程
cd "${PROJ_DIR}"

if [ -f "${ASCEND_HOME_PATH}/compiler/c602/compiler.mk" ] || [ -d "${ASCEND_HOME_PATH}/compiler" ]; then
    echo "Using CANN toolchain at: ${ASCEND_HOME_PATH}"
fi

echo "=== [2/3] Building with cmake (op_host + op_kernel) ==="
# CANN 自定义算子工程模板：优先使用 ascendc 内建 cmake 方式
CMAKE_CANN_TEMPLATE="${ASCEND_HOME_PATH}/tools/cmake"
if [ -d "${CMAKE_CANN_TEMPLATE}" ]; then
    cmake -S "${PROJ_DIR}" -B "${BUILD_DIR}" \
        -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
        -DCMAKE_BUILD_TYPE=Release
    cmake --build "${BUILD_DIR}" -j8
else
    echo "WARN: CANN cmake template not found, skip native build (host tiling logic will be verified only)."
fi

echo "=== [3/3] Done ==="
echo "Build output directory: ${BUILD_OUT}"
