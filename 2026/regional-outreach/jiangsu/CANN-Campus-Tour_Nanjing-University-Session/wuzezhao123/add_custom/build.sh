#!/bin/bash
# =============================================================================
# add_custom 算子工程构建入口脚本
#
# 用法:
#   ./build.sh                 # 使用默认构建目标（ascend910b）
#   ./build.sh ascend910b      # 指定 AI 处理器系列构建
#
# 前置条件: 已安装 CANN 并加载环境变量，例如:
#   source /usr/local/Ascend/cann/set_env.sh
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

# 若未加载 CANN 环境变量，尝试默认安装路径
if [ -z "${ASCEND_HOME_PATH:-}" ] && [ -f /usr/local/Ascend/cann/set_env.sh ]; then
    source /usr/local/Ascend/cann/set_env.sh
fi

if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    echo "错误: 未检测到 CANN 安装路径，请先执行: source /usr/local/Ascend/cann/set_env.sh"
    exit 1
fi

SOC_SERIES="${1:-${ASCEND_SOC_SERIES:-ascend910b}}"
BUILD_DIR="build"

echo ">>> CANN 安装路径 : ${ASCEND_HOME_PATH}"
echo ">>> 构建目标      : ${SOC_SERIES}"

# 1. 配置
cmake -S . -B "${BUILD_DIR}" -DASCEND_SOC_SERIES="${SOC_SERIES}"

# 2. 编译并打包（binary: 生成算子库；package: 打包为 .run 安装包）
cmake --build "${BUILD_DIR}" --target binary package --parallel 8

echo ""
echo ">>> 构建完成！算子安装包(.run)位于: ${SCRIPT_DIR}/${BUILD_DIR}/"
ls -l "${BUILD_DIR}"/*_opp_*.run 2>/dev/null || true
echo ""
echo "后续步骤:"
echo "  1) 部署算子: ./scripts/install.sh  （或手动执行 build/ 下的 .run 安装包）"
echo "  2) 验证算子: ./scripts/run_test.sh"
