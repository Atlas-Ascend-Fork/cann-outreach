#!/usr/bin/env bash
# =============================================================================
# Gcd123 一键验证脚本（CPU 侧，无需 NPU）
#
# 流程：
#   1. gen_data.py       生成 4D broadcast float16 测试数据（build/data/）
#   2. golden.py         计算 numpy 参考结果 expected_out.bin
#   3. verify_result.py  （可选）与 NPU 实际输出比对
#
# 用法：
#   bash scripts/run_test.sh                    # 生成数据 + 参考结果
#   bash scripts/run_test.sh <actual_out.bin>   # 额外比对实际输出
#
# NPU 端到端测试（需 CANN + 已安装算子包 + torch_npu）：
#   python3 scripts/test_gcd123.py
# =============================================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

python3 gen_data.py
python3 golden.py

if [ "$#" -ge 1 ]; then
    python3 verify_result.py "$1"
else
    echo ""
    echo "数据与参考结果已生成。NPU 实际输出就绪后执行："
    echo "  python3 verify_result.py <actual_out.bin>"
fi
