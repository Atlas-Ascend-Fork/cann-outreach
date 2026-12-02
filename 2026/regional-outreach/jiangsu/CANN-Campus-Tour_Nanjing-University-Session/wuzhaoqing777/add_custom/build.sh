#!/usr/bin/env bash
# =============================================================================
# add_custom 算子工程构建脚本
#
# 用法：
#   ./build.sh [BUILD_DIR] [SOC_SERIES] [NO_PACK]
#     BUILD_DIR   构建输出目录，默认 ./build
#     SOC_SERIES  目标硬件系列，默认取 scripts/build_info.sh 的 DEFAULT_SOC_SERIES
#     NO_PACK     置 1 则仅构建、不打包算子包（默认 0，构建后自动打包）
#
# 流程：cmake 配置 -> make 编译 -> scripts/pack.sh 生成算子包
#
# 前置条件：
#   1. 已安装 CANN，并已 source 其 set_env.sh（设置 ASCEND_TOOLKIT_HOME 等）
#   2. 当前环境可访问 CANN 提供的 npu_op_* CMake 接口
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 加载版本 / 算子信息（提供 OP_NAME、DEFAULT_SOC_SERIES 等）
# shellcheck source=scripts/build_info.sh
source "${SCRIPT_DIR}/scripts/build_info.sh"

BUILD_DIR="${1:-build}"
SOC_SERIES="${2:-${DEFAULT_SOC_SERIES:-ascend910b}}"
NO_PACK="${3:-0}"

# 若未设置 CANN 环境变量，给出提示（不自动 source，路径因安装而异）
if [ -z "${ASCEND_TOOLKIT_HOME:-}" ]; then
    echo "[WARN] 未检测到 ASCEND_TOOLKIT_HOME。"
    echo "       请先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    echo "       （请替换为实际 CANN 安装路径）"
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake \
    -DASCEND_SOC_SERIES="${SOC_SERIES}" \
    -DCMAKE_BUILD_TYPE=Release \
    "${SCRIPT_DIR}"

make -j"$(nproc)"

echo "==================================================================="
echo " 构建完成。产物目录: ${BUILD_DIR}"
echo "==================================================================="

# 默认构建后自动打包算子包
if [ "${NO_PACK}" != "1" ]; then
    "${SCRIPT_DIR}/scripts/pack.sh" "${BUILD_DIR}"
fi
