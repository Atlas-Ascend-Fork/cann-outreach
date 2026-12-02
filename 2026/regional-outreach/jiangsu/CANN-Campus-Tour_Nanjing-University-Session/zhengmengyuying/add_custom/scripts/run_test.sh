#!/bin/bash
# add_custom 算子测试辅助脚本：生成数据并在有运行环境时执行算子验证
# 用法: bash scripts/run_test.sh [N2] [N1]
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
N2="${1:-8}"
N1="${2:-128}"
DATA_DIR="$SCRIPT_DIR/data"

# 1. 生成输入数据与 golden 结果
python3 "$SCRIPT_DIR/gen_data.py" "$N2" "$N1" "$DATA_DIR"

# 2. 若在昇腾环境且已编译出算子，可通过 ace/自定义工程方式执行算子得到 z.bin，
#    此处若存在输出文件则自动校验；否则提示用户在执行环境中运行算子。
if [ -f "$DATA_DIR/z.bin" ]; then
    python3 "$SCRIPT_DIR/verify_result.py" "$DATA_DIR/z.bin" "$DATA_DIR/golden_z.bin" $((N2 * N1))
else
    echo "[run_test] data generated at $DATA_DIR"
    echo "[run_test] 请在昇腾执行环境中运行算子生成 $DATA_DIR/z.bin，然后执行:"
    echo "[run_test]   python3 scripts/verify_result.py data/z.bin data/golden_z.bin $((N2 * N1))"
fi
