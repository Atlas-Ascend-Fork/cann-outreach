#!/usr/bin/env bash
# ============================================================================
# add_custom 算子构建入口
#
# 用法:
#   ./build.sh                   # 使用环境变量或默认 CANN 路径构建
#   ./build.sh -p <cann路径>     # 显式指定 CANN 安装路径
#   ./build.sh -c                # 清理构建目录后重新构建
#
# 构建产物位于 ./build/output/：
#   - libadd_custom_host.so     Host 侧算子库（算子原型注册 + Tiling）
#   - libadd_custom_kernel.so   Kernel 侧算子库（Ascend C 编译）
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CANN_PATH=""
CLEAN=0

while getopts "p:c" opt; do
    case "${opt}" in
        p) CANN_PATH="${OPTARG}" ;;
        c) CLEAN=1 ;;
        *) echo "用法: $0 [-p <cann_path>] [-c]" >&2; exit 1 ;;
    esac
done

# 解析 CANN 安装路径：参数 > 环境变量 > 默认路径
if [ -z "${CANN_PATH}" ]; then
    CANN_PATH="${ASCEND_HOME_PATH:-${ASCEND_AISTUDIO_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
fi

if [ ! -d "${CANN_PATH}" ]; then
    echo "[ERROR] 未找到 CANN 安装路径: ${CANN_PATH}" >&2
    echo "        请通过 -p 参数指定，或设置 ASCEND_HOME_PATH 环境变量" >&2
    exit 1
fi

BUILD_DIR="${SCRIPT_DIR}/build"
JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

if [ "${CLEAN}" -eq 1 ]; then
    echo "[build] 清理构建目录: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
fi

echo "[build] CANN 路径: ${CANN_PATH}"
echo "[build] 并行度  : ${JOBS}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_HOME_PATH="${CANN_PATH}"

cmake --build "${BUILD_DIR}" -j "${JOBS}"

echo ""
echo "[build] 构建完成！产物位于: ${BUILD_DIR}/output"
ls -l "${BUILD_DIR}/output"
