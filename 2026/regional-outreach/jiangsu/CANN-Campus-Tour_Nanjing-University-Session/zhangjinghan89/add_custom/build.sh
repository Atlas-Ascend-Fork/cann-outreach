#!/usr/bin/env bash
# =============================================================================
# add_custom 算子构建入口脚本
#
# 用法：
#   ./build.sh                  # 默认构建目标 ascend910b1
#   ./build.sh ascend910b1      # 指定构建目标（SOC 系列）
#
# 前置条件：已安装 CANN 软件包，并已加载环境变量：
#   source /usr/local/Ascend/cann/set_env.sh
#   （若 CANN 安装在其他路径，请先自行加载对应 set_env.sh）
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

SOC_SERIES="${1:-ascend910b1}"

# 若未加载 CANN 环境，尝试按默认路径加载
if [ -z "${ASCEND_HOME_PATH:-}" ] && [ -f /usr/local/Ascend/cann/set_env.sh ]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/cann/set_env.sh
fi

echo ">>> [1/2] cmake 配置（构建目标: ${SOC_SERIES}）"
cmake -S . -B build -DASCEND_SOC_SERIES="${SOC_SERIES}"

echo ">>> [2/2] 编译并打包"
cmake --build build --target binary package --parallel 8

echo ">>> 构建成功，算子安装包位于 ${SCRIPT_DIR}/build 目录：custom_opp_*.run"
echo "    部署方式：./build/custom_opp_*.run"
