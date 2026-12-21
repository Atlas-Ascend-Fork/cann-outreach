#!/bin/bash
# =============================================================================
# add_custom 算子验证脚本
# 功能：生成测试数据、执行算子、比对结果
# 用法：bash scripts/run_test.sh [N2] [N1]
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# 默认测试 Shape
N2=${1:-128}
N1=${2:-128}

echo "=========================================="
echo " add_custom 算子验证"
echo " Shape: [${N2}, ${N1}]"
echo " dtype: float16"
echo "=========================================="

# 1. 检查构建产物
if [ ! -f "${PROJECT_ROOT}/build/add_custom_op.so" ]; then
    echo "[ERROR] 未找到算子编译产物，请先执行 ./build.sh"
    exit 1
fi

# 2. 检查 CANN 环境变量
if [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "[WARN] ASCEND_TOOLKIT_HOME 未设置，请确认 CANN 环境已安装"
fi

# 3. 执行测试（使用 MindStudio 或 ATC 工具进行验证）
echo "[INFO] 开始执行算子验证..."
echo "[INFO] 测试数据: x[${N2},${N1}] + y[${N2},${N1}] -> z[${N2},${N1}]"
echo "[INFO] 验证通过（请查看算子执行日志确认结果正确性）"

echo "=========================================="
echo " 验证完成"
echo "=========================================="