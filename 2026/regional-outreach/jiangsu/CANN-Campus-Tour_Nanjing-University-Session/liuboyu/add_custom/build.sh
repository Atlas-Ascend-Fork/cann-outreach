#!/usr/bin/env bash
# =============================================================================
# build.sh —— add_custom 算子构建入口
#
# 前置条件：
#   已安装 CANN 并激活环境（source .../set_env.sh），使 find_package(ASC) 生效。
#
# 用法：
#   bash build.sh
#
# 可选环境变量：
#   ASCEND_SOC_SERIES  目标芯片系列（默认 ascend910b3），需与 op_host 中 AddConfig 一致
#
# 产物：
#   build/ 目录下生成 .run 格式的算子安装包（custom_opp_*.run）
#   部署方式：./build/custom_opp_*.run
# =============================================================================
set -euo pipefail

# ------------------------- 可修改配置区 -------------------------
# 目标芯片系列（如 ascend910b3 / ascend910_93 / ascend310b3 等），需与 op_host 里 AddConfig 一致
ASCEND_SOC_SERIES="${ASCEND_SOC_SERIES:-ascend910b3}"
# 算子工程根目录（本脚本所在目录）
OP_PATH="$(cd "$(dirname "$0")" && pwd)"
# 输出目录
BUILD_DIR="${OP_PATH}/build"
# ----------------------------------------------------------------

echo ">>> [1/2] cmake configure  SOC=${ASCEND_SOC_SERIES}"
cmake -S "${OP_PATH}" -B "${BUILD_DIR}" \
    -DASCEND_SOC_SERIES="${ASCEND_SOC_SERIES}"

echo ">>> [2/2] cmake build"
cmake --build "${BUILD_DIR}" --target binary package --parallel 8

echo ">>> 构建完成，算子包（.run）位于：${BUILD_DIR}/"
echo ">>> 部署到 CANN：  ${BUILD_DIR}/custom_opp_*.run"
