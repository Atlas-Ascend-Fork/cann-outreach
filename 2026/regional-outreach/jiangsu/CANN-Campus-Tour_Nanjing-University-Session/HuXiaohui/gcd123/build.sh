#!/bin/bash
# ============================================================
# Gcd123 AscendC 算子构建入口
#
# 用法:
#   ./build.sh                              # 默认构建（目标 ascend910b）
#   KERNEL_TYPE=ascend310p ./build.sh       # 指定目标芯片
#   BUILD_OUT=/path/to/out ./build.sh       # 自定义构建输出目录
#
# 说明：默认输出目录在工程之外（/tmp/gcd123_build），保证交付目录干净，
# 不会在工程内产生 build/、缓存等编译产物。
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KERNEL_TYPE="${KERNEL_TYPE:-ascend910b}"
BUILD_OUT="${BUILD_OUT:-/tmp/gcd123_build}"

# 1. 定位 CANN 包路径
if [ -z "${ASCEND_HOME_PATH}" ]; then
    for path in /usr/local/Ascend/ascend-toolkit/latest \
                /usr/local/Ascend/nnae/latest \
                "${HOME}/Ascend/ascend-toolkit/latest"; do
        if [ -d "${path}" ]; then
            ASCEND_HOME_PATH="${path}"
            break
        fi
    done
fi
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未找到 CANN 包路径，请先 source set_env.sh 或设置 ASCEND_HOME_PATH 环境变量。" >&2
    exit 1
fi
# shellcheck disable=SC1091
[ -f "${ASCEND_HOME_PATH}/set_env.sh" ] && . "${ASCEND_HOME_PATH}/set_env.sh"
export ASCEND_HOME_PATH

echo "[INFO] CANN 路径: ${ASCEND_HOME_PATH}"
echo "[INFO] 目标芯片: ${KERNEL_TYPE}"
echo "[INFO] 输出目录: ${BUILD_OUT}"

# 2. CMake 配置 + 构建
cmake -S "${SCRIPT_DIR}" -B "${BUILD_OUT}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
    -DASCEND_TARGET_TYPE="${KERNEL_TYPE}"

cmake --build "${BUILD_OUT}" -j "$(nproc 2>/dev/null || echo 4)"

echo "[INFO] 构建完成。产物目录: ${BUILD_OUT}"
echo "[INFO] Host 侧算子库: $(find "${BUILD_OUT}" -name 'libgcd123_ops.so' 2>/dev/null | head -n 1)"
