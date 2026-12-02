#!/bin/bash
# add_custom 算子构建入口
# 用法: ./build.sh
# 依赖: CANN 基础开发环境（需先执行 setenv.bash 或 source ~/.bashrc 使编译工具链可用）

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

ASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"

echo "[INFO] CANN package path: ${ASCEND_CANN_PACKAGE_PATH}"
echo "[INFO] Build directory:   ${BUILD_DIR}"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cd "${BUILD_DIR}"

cmake -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}" \
      "${SCRIPT_DIR}"

make -j$(nproc)

echo "[INFO] Build finished. Output:"
find "${BUILD_DIR}" -name "*.zip" -o -name "lib*.so" | grep -v CMakeFiles

echo "[INFO] 使用 scripts/verify_add_custom.py 可进行结果验证，详见 README.md"
