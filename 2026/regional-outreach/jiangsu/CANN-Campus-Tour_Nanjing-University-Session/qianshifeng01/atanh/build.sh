#!/bin/bash
# ============================================================================
# atanh 算子构建入口
# 用法：bash build.sh [-v]
#   -v: 同时编译 CPU 侧仿真（如环境支持）
# 依赖：已安装 Ascend CANN Toolkit（默认路径 /usr/local/Ascend/ascend-toolkit/latest）
# ============================================================================
set -e

CUR_DIR=$(cd "$(dirname "$0")" && pwd)

# CANN 环境准备
export ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
if [ -f "${ASCEND_CANN_PACKAGE_PATH}/bin/setenv.bash" ]; then
    source "${ASCEND_CANN_PACKAGE_PATH}/bin/setenv.bash"
fi

BUILD_DIR="${CUR_DIR}/build_out"
INSTALL_DIR="${CUR_DIR}/dist"

echo "[atanh] CANN package : ${ASCEND_CANN_PACKAGE_PATH}"
echo "[atanh] build dir    : ${BUILD_DIR}"

rm -rf "${BUILD_DIR}" "${INSTALL_DIR}"
mkdir -p "${BUILD_DIR}" "${INSTALL_DIR}"

# CMake 配置 + 编译
cmake -S "${CUR_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}"
cmake --build "${BUILD_DIR}" -j"$(nproc)"

# 拷贝产物到 dist/
find "${BUILD_DIR}" -maxdepth 2 -type f \( -name "*.so" -o -name "*.o" \) \
     -exec cp -f {} "${INSTALL_DIR}/" \; 2>/dev/null || true

echo "[atanh] build done, outputs in ${INSTALL_DIR}"
