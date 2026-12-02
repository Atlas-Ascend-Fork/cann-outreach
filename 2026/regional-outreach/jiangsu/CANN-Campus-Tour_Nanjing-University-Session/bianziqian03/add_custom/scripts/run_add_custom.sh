#!/bin/bash
# add_custom 算子端到端验证脚本：构建 -> 生成数据 -> 执行算子 -> 结果比对。
# 用法: bash scripts/run_add_custom.sh [SOC_VERSION] [N2] [N1]
set -e

CUR_DIR=$(cd "$(dirname "$0")" && pwd)
PROJ_DIR=$(dirname "$CUR_DIR")
DATA_DIR="$CUR_DIR/data"
SOC_VERSION=${1:-ascend910b}
N2=${2:-8}
N1=${3:-128}

echo "========== [1/4] 构建算子 =========="
bash "$PROJ_DIR/build.sh" "$SOC_VERSION"

echo "========== [2/4] 生成测试数据 =========="
rm -rf "$DATA_DIR"
python3 "$CUR_DIR/gen_data.py" --shape "$N2" "$N1" --out-dir "$DATA_DIR"

echo "========== [3/4] 执行算子 (pyACL) =========="
python3 "$CUR_DIR/add_custom_acl.py" --data-dir "$DATA_DIR" --shape "$N2" "$N1"

echo "========== [4/4] 结果比对 =========="
python3 "$CUR_DIR/verify_result.py" \
    --actual "$DATA_DIR/z.bin" \
    --golden "$DATA_DIR/golden.bin"

echo "[INFO] add_custom 算子验证通过。"
