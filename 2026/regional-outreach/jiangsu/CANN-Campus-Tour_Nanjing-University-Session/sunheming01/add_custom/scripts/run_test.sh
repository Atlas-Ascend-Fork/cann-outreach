#!/bin/bash
# run_test.sh —— add_custom 算子端到端验证辅助脚本
# 流程: 生成测试数据 -> 提示如何编译部署算子 -> 比对结果
# 说明: 本脚本依赖已安装的 CANN Toolkit 与昇腾环境，
#       实际的算子加载调用可参考 CANN 包中的自定义算子样例执行框架完成。
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"

echo "=== Step 1: generate test data ==="
python3 "${SCRIPT_DIR}/gen_data.py"

echo "=== Step 2: build operator ==="
bash "${PROJECT_DIR}/build.sh"

echo "=== Step 3: verify ==="
echo "在昇腾环境下加载算子并执行后，将输出保存为 actual_z.npy，然后运行:"
echo "  python3 ${SCRIPT_DIR}/verify_result.py actual_z.npy"
