#!/bin/bash
# ---------------------------------------------------------------------------
# atanh 算子测试流程：生成数据 -> 运行算子（需宿主侧调用框架）-> 校验结果
# 用法: bash scripts/run_test.sh
# 说明：步骤 2 需在装有 CANN 且具备目标硬件的环境下，通过
#       msopst / aicore 仿真 / 自建 ACL 用例调用算子生成 y.bin；
#       在纯 x86 环境下可跳过该步，仅用 verify_result.py 对拍已有输出。
# ---------------------------------------------------------------------------
set -e
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJ_DIR=$(cd "$SCRIPT_DIR/.." && pwd)

echo "[1/3] 生成测试数据 x.bin / y_ref.bin"
python3 "$SCRIPT_DIR/gen_data.py"

echo "[2/3] 运行算子生成 y.bin"
echo "      （请在目标环境通过 msopst 或 ACL 用例调用算子，输出写入 y.bin）"

echo "[3/3] 校验输出"
python3 "$SCRIPT_DIR/verify_result.py" y.bin y_ref.bin
