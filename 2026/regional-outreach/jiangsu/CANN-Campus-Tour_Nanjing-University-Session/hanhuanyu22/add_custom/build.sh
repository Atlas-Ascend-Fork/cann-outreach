#!/usr/bin/env bash
# add_custom 算子构建入口脚本
# 用法: bash build.sh [输出目录]（默认 ./build_out）
set -e

CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT_DIR=${1:-${CUR_DIR}/build_out}
VERSION=${ASCEND_CANN_VERSION:-latest}

if [ ! -d "${HOME}/Ascend/ascend-toolkit/${VERSION}" ]; then
    echo "[ERROR] Ascend CANN toolkit not found at ~/Ascend/ascend-toolkit/${VERSION}"
    echo "        Please set ASCEND_CANN_VERSION or install CANN toolkit first."
    exit 1
fi

echo "[INFO] source CANN environment..."
if [ -f "${HOME}/Ascend/ascend-toolkit/set_env.sh" ]; then
    source "${HOME}/Ascend/ascend-toolkit/set_env.sh"
else
    source "${HOME}/Ascend/ascend-toolkit/${VERSION}/set_env.sh"
fi

echo "[INFO] building add_custom operator, output: ${OUT_DIR}"
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

cmake -B "${OUT_DIR}" \
      -S "${CUR_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="${OUT_DIR}/output"
cmake --build "${OUT_DIR}" --target all -j8
cmake --install "${OUT_DIR}"

echo "[INFO] build done. Artifacts: ${OUT_DIR}/output/"
