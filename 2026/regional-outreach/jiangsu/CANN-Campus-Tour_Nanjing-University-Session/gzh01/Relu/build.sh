#!/bin/bash
# Relu 算子构建入口
# 用法: ./build.sh [CANN包路径, 默认 /usr/local/Ascend/ascend-toolkit/latest]
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANN_PATH="${1:-/usr/local/Ascend/ascend-toolkit/latest}"
BUILD_DIR="${SCRIPT_DIR}/build"
OUT_DIR="${SCRIPT_DIR}/build_out"

if [ ! -d "${CANN_PATH}" ]; then
    echo "[ERROR] CANN toolkit not found at ${CANN_PATH}"
    echo "Usage: ./build.sh <CANN_TOOLKIT_PATH>"
    exit 1
fi

# 加载 CANN 环境变量
source "${CANN_PATH}/bin/setenv.bash" 2>/dev/null || source "${CANN_PATH}/set_env.sh" 2>/dev/null || true

echo "[INFO] CANN path : ${CANN_PATH}"
echo "[INFO] Build dir  : ${BUILD_DIR}"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake .. -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}" \
         -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc)"

mkdir -p "${OUT_DIR}"
cp -f librelu_host.so "${OUT_DIR}/" 2>/dev/null || true
echo "[INFO] Build finished. Outputs in ${OUT_DIR}"
