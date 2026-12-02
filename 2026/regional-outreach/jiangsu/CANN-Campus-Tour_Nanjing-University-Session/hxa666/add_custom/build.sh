#!/bin/bash
# ============================================================
# add_custom 算子构建入口
# 用法：bash build.sh [-v]
# 依赖：CANN Toolkit（默认 /usr/local/Ascend/ascend-toolkit/latest，
#       可通过环境变量 ASCEND_CANN_PACKAGE_PATH 覆盖）
# ============================================================
set -e

CUR_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${CUR_DIR}/build_out"
ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}

if [ ! -d "${ASCEND_CANN_PACKAGE_PATH}" ]; then
    echo "[ERROR] CANN Toolkit not found at ${ASCEND_CANN_PACKAGE_PATH}"
    echo "        Please set ASCEND_CANN_PACKAGE_PATH to your CANN install path."
    exit 1
fi

echo "[INFO] Start to build add_custom operator."
echo "[INFO] CANN package path: ${ASCEND_CANN_PACKAGE_PATH}"

# 清理历史构建产物，保证可重复构建
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

# 1) CMake 配置 + 编译
cmake -B "${BUILD_DIR}" -S "${CUR_DIR}" \
      -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}" \
      -DCMAKE_INSTALL_PREFIX="${BUILD_DIR}"
cmake --build "${BUILD_DIR}" -j8
cmake --install "${BUILD_DIR}"

echo "[INFO] Build finished. Artifacts are in ${BUILD_DIR}/dist"
exit 0
