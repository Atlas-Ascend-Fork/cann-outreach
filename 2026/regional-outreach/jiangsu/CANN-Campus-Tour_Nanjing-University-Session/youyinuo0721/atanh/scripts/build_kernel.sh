#!/bin/bash
# ============================================================================
# 备用编译脚本：不依赖 cmake，直接调用 ccec / g++
# 用法:  bash scripts/build_kernel.sh
# ============================================================================
set -e

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
if [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    export ASCEND_HOME_PATH
fi
SOC_VERSION=${SOC_VERSION:-ascend910b1}
OUT_DIR="${ROOT_DIR}/build_out"
mkdir -p "${OUT_DIR}"

# Kernel 侧：ccec 编译
CCEC="${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin/ccec"
if [ -x "${CCEC}" ]; then
    for f in "${ROOT_DIR}"/op_kernel/*.cpp; do
        echo "[INFO] ccec compiling $(basename "$f")"
        "${CCEC}" --cce-aicore-arch "${SOC_VERSION}" -O2 -c "$f" \
            -I"${ASCEND_HOME_PATH}/include" \
            -I"${ROOT_DIR}/op_host" \
            -o "${OUT_DIR}/$(basename "$f" .cpp).o"
    done
else
    echo "[WARN] 未找到 ccec 编译器，跳过 Kernel 侧编译"
fi

# Host 侧：g++ 编译为动态库
echo "[INFO] g++ compiling host side"
g++ -std=c++14 -fPIC -shared \
    "${ROOT_DIR}"/op_host/*.cpp \
    -I"${ROOT_DIR}/op_host" \
    -I"${ASCEND_HOME_PATH}/include" \
    -I"${ASCEND_HOME_PATH}/include/graph" \
    -I"${ASCEND_HOME_PATH}/include/exe_graph" \
    -I"${ASCEND_HOME_PATH}/include/register" \
    -o "${OUT_DIR}/libophost.so"

echo "[INFO] 备用编译完成，产物目录: ${OUT_DIR}"
