#!/bin/bash
# =============================================================================
# add_custom 算子构建入口脚本
#
# 用法:
#   ./build.sh                          # 使用默认 CANN 路径与构建目标 ascend910b
#   ./build.sh /path/to/cann ascend310p3  # 指定 CANN 路径与构建目标(计算单元)
#   也可通过环境变量提供: ASCEND_CANN_PACKAGE_PATH、ASCEND_SOC_SERIES
#
# 前置: 请先加载 CANN 环境变量，例如:
#   source /usr/local/Ascend/cann/set_env.sh
# =============================================================================
set -e

CANN_PACKAGE_PATH=${1:-${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann}}
SOC_SERIES=${2:-${ASCEND_SOC_SERIES:-ascend910b}}

echo "[build] CANN 包路径: ${CANN_PACKAGE_PATH}"
echo "[build] 构建目标(计算单元): ${SOC_SERIES}"

if [ ! -d "${CANN_PACKAGE_PATH}" ]; then
    echo "[build] 错误: CANN 包路径不存在: ${CANN_PACKAGE_PATH}" >&2
    echo "[build] 请检查 CANN 安装路径，或显式传入: ./build.sh <CANN包路径> [计算单元]" >&2
    exit 1
fi

cmake -S . -B build \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PACKAGE_PATH}" \
    -DASCEND_SOC_SERIES="${SOC_SERIES}"

cmake --build build --target binary package --parallel 8

echo ""
echo "[build] 构建完成，算子包: build/custom_opp_*.run"
echo "[build] 后续步骤:"
echo "  1. 部署: sh build/custom_opp_*.run    (或 bash scripts/deploy.sh)"
echo "  2. 验证: python3 scripts/run_test.py"
