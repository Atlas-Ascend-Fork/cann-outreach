#!/bin/bash
# Relu 自定义算子工程打包脚本（自定义算子工程打包相关脚本所在目录 scripts/）
#
# 用法:
#   ./build.sh [soc]          # 顶层入口，转发到本脚本
#   ./scripts/opbuild.sh [soc]
#
# 参数:
#   [soc]  AI 处理器系列（如 Ascend910B / Ascend310P），缺省读取
#          ASCEND_SOC_SERIES / ASCEND_COMPUTE_UNIT 环境变量，再缺省为占位符 ascendxxx
#
# 前置条件:
#   1. 已安装 CANN 软件包（含 ascend-toolkit），且已执行
#      source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   2. Linux + cmake >= 3.19（算子编译需在安装了昇腾 NPU 的 Linux 环境进行）
#
# 产物:
#   工程目录下 build_out/，其中包含算子安装包 custom_opp_*.run

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
BUILD_DIR=${BUILD_DIR:-${PROJECT_DIR}/build_out}

if [ -z "${ASCEND_HOME_PATH}" ] && [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "警告: 未检测到 ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME，请先设置 CANN 环境:"
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
fi

SOC_TARGET=${1:-${ASCEND_SOC_SERIES:-${ASCEND_COMPUTE_UNIT:-ascendxxx}}}

echo "==> 配置 Relu 算子工程 (ASCEND_COMPUTE_UNIT=${SOC_TARGET})"
cmake -S "${PROJECT_DIR}" -B "${BUILD_DIR}" -DASCEND_COMPUTE_UNIT="${SOC_TARGET}"

echo "==> 编译并打包"
cmake --build "${BUILD_DIR}" --target binary package --parallel 8

echo "==> 完成，产物目录: ${BUILD_DIR}"
ls -l "${BUILD_DIR}"/*.run 2>/dev/null || true
echo ""
echo "下一步: 安装算子包"
echo "  ${BUILD_DIR}/custom_opp_*.run"
