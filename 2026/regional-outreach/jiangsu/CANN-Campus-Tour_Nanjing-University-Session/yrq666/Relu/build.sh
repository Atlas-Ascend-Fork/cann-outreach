#!/bin/bash
# Relu 自定义算子编译脚本
#
# 用法:
#   ./build.sh                 # 编译算子 run 包
#   ./build.sh clean           # 清理 build 目录
#   ./build.sh Ascend910B      # 指定 AI 处理器系列编译（需与 op_host/relu.cpp 的 AddConfig 一致）
#
# 前置条件:
#   1. 已安装 CANN 软件包（含 ascend-toolkit）
#   2. 已设置 CANN 环境: source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   3. Linux + cmake >= 3.19（算子编译需在安装了昇腾 NPU 的 Linux 环境进行）

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR=${SCRIPT_DIR}/build
SOC_SERIES=${1:-${ASCEND_SOC_SERIES:-ascendxxx}}

if [ "$SOC_SERIES" == "clean" ]; then
    rm -rf "${BUILD_DIR}"
    echo "已清理: ${BUILD_DIR}"
    exit 0
fi

if ! command -v cmake >/dev/null 2>&1; then
    echo "错误: 未找到 cmake（要求 >= 3.19）"
    exit 1
fi

if [ -z "${ASCEND_HOME_PATH}" ] && [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "警告: 未检测到 ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME，请先设置 CANN 环境:"
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
fi

echo "==> 配置工程 (ASCEND_SOC_SERIES=${SOC_SERIES})"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DASCEND_SOC_SERIES="${SOC_SERIES}"

echo "==> 编译算子"
cmake --build "${BUILD_DIR}" --target binary package --parallel 8

echo "==> 编译完成，算子 run 包位于: ${BUILD_DIR}"
ls -l "${BUILD_DIR}"/*.run 2>/dev/null || true
echo ""
echo "下一步: 安装算子包"
echo "  ${BUILD_DIR}/custom_opp_*.run"
