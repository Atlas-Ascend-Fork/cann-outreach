#!/usr/bin/env bash
# =============================================================================
# add_custom 算子构建入口脚本
#
# 用法:
#   ./build.sh [SOC_SERIES]
#
# 参数:
#   SOC_SERIES  AI 处理器系列，默认 ascend910b；需与 op_host/add_custom.cpp
#               中 AddConfig 的取值保持一致（如 ascend910b / ascend310b）
#
# 前置条件:
#   已安装 CANN 并加载环境变量，例如:
#     source /usr/local/Ascend/ascend-toolkit/set_env.sh
# =============================================================================
set -euo pipefail

# 构建目标：命令行参数 > 环境变量 ASCEND_SOC_SERIES > 默认值
SOC_SERIES="${1:-${ASCEND_SOC_SERIES:-ascend910b}}"

# 检查 CANN 环境变量
if [[ -z "${ASCEND_HOME:-}" ]]; then
    echo "[build] ERROR: 未检测到 ASCEND_HOME 环境变量。"
    echo "[build] 请先加载 CANN 环境变量，例如:"
    echo "[build]   source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

echo "[build] 构建目标   : ${SOC_SERIES}"
echo "[build] ASCEND_HOME: ${ASCEND_HOME}"

# 清理并创建构建目录
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# CMake 配置 + 编译
cmake -DASCEND_SOC_SERIES="${SOC_SERIES}" "${SCRIPT_DIR}"
make -j"$(nproc)"

echo "[build] 构建完成，算子包输出目录: ${BUILD_DIR}/${vendor_name:-customize}/"
