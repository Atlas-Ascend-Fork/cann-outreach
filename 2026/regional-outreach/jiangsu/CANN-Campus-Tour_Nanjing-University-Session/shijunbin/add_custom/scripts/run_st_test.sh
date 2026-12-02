#!/bin/bash
# ============================================================================
# add_custom算子ST验证脚本（基于CANN msOpST工具）
#
# 用法:
#   ./run_st_test.sh [soc_version]
#   例如: ./run_st_test.sh Ascend910B3
#
# 前置条件:
#   1. 已通过 ../build.sh 编译并安装add_custom算子包
#   2. 已加载CANN环境变量: source /usr/local/Ascend/cann/set_env.sh
# ============================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(dirname "$SCRIPT_DIR")

# 1. 解析参数
SOC=${1:-Ascend910B3}

# 2. ST测试所需环境变量（${INSTALL_DIR}为CANN安装目录）
INSTALL_DIR=${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann}
ARCH_OS=$(uname -m)-linux
export DDK_PATH=${INSTALL_DIR}
export NPU_HOST_LIB=${INSTALL_DIR}/${ARCH_OS}/devlib

# 3. 定位msOpST工具
MSOPST_BIN=${INSTALL_DIR}/python/site-packages/bin/msopst
if [ ! -x "$MSOPST_BIN" ]; then
    MSOPST_BIN=$(command -v msopst || true)
fi
if [ -z "$MSOPST_BIN" ]; then
    echo "错误: 未找到msOpST工具，请确认CANN开发套件已正确安装。"
    exit 1
fi

# 4. 生成并执行测试用例
OUT_DIR=${PROJECT_DIR}/st_out
mkdir -p "$OUT_DIR"

"$MSOPST_BIN" run \
    -i "${SCRIPT_DIR}/AddCustom_case.json" \
    -soc "${SOC}" \
    -out "${OUT_DIR}"

echo "=========================================="
echo "ST测试执行完成，报告位于: $OUT_DIR"
