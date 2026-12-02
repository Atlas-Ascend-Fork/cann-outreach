#!/bin/bash
# build.sh: build entry for add_custom operator project
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
OUT_DIR="${SCRIPT_DIR}/dist"

ASCEND_HOME="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"

echo "[add_custom] using CANN toolkit: ${ASCEND_HOME}"

# 1. Host side: generate operator framework (opc) via CANN tool chain if available
# 2. Kernel side: build aicore kernel via毕昇编译器 (bisheng) with custom option

mkdir -p "${BUILD_DIR}" "${OUT_DIR}"

cd "${BUILD_DIR}"
cmake .. -DCMAKE_BUILD_TYPE=Release -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME}"
make -j$(nproc)

cp -f ${BUILD_DIR}/*.o ${OUT_DIR}/ 2>/dev/null || true
echo "[add_custom] build finished, artifacts in ${OUT_DIR}"
