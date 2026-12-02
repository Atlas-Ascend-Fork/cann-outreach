#!/bin/bash
# atanh 算子构建入口
# 用法: bash build.sh
set -e

CUR_DIR=$(cd "$(dirname "$0")" && pwd)
ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}

if [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    source "${ASCEND_HOME_PATH}/set_env.sh"
fi

echo "[build.sh] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

BUILD_DIR=${CUR_DIR}/dist
mkdir -p "${BUILD_DIR}"

# Host 侧与 Kernel 侧统一由 CMake 驱动
# （Kernel 侧由 CMakeLists.txt 调用 scripts/build_kernel.sh 完成）
cmake -B "${BUILD_DIR}" -S "${CUR_DIR}" \
      -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
      -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j8

echo "[build.sh] Build finished. Artifacts are in ${BUILD_DIR}."
