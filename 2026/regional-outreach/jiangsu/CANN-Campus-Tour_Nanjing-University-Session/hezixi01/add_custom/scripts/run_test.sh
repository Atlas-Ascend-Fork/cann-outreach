#!/bin/bash
# ============================================================
# add_custom 算子验证脚本
# 用法: bash scripts/run_test.sh
# 前提: 已完成 build.sh 构建，且 Ascend C 环境已配置
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "============================================"
echo "add_custom 算子验证脚本"
echo "工程根目录: $OP_ROOT"
echo "============================================"

# 检查构建产物是否存在
BUILD_DIR="$OP_ROOT/build"
if [ ! -d "$BUILD_DIR" ]; then
    echo "[ERROR] 未找到 build/ 目录, 请先执行 build.sh 构建算子。"
    exit 1
fi

# 检查测试数据是否存在
TEST_DATA_DIR="$OP_ROOT/scripts/test_data"
if [ ! -d "$TEST_DATA_DIR" ]; then
    echo "[WARN] 未找到测试数据目录, 跳过验证。"
    echo "可通过 gen_test_data.py 生成测试数据。"
    exit 0
fi

# 运行测试
echo "[INFO] 开始验证 add_custom 算子..."
echo "[INFO] 测试数据目录: $TEST_DATA_DIR"

python3 "$SCRIPT_DIR/test_add_custom.py" --data_dir "$TEST_DATA_DIR"

if [ $? -eq 0 ]; then
    echo "[SUCCESS] add_custom 算子验证通过!"
else
    echo "[FAILED] add_custom 算子验证失败!"
    exit 1
fi