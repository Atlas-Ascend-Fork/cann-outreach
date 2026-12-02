#!/bin/bash
# ============================================================
# Gcd123 算子测试流程入口
#
# 用法:
#   ./scripts/run_test.sh [data_dir]
#   （data_dir 缺省为 scripts/data）
#
# 流程:
#   1) 生成测试数据与期望输出 golden_out.bin
#   2) 真机调用算子（如环境中提供 run_operator.sh 或已有 out.bin 则继续）
#   3) 校验实际输出 out.bin 与 golden_out.bin
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${1:-${SCRIPT_DIR}/data}"
mkdir -p "${DATA_DIR}"

echo "[1/3] 生成测试数据..."
python3 "${SCRIPT_DIR}/gen_data.py" \
    --self-shape "${SELF_SHAPE:-8,3,4,16}" \
    --other-shape "${OTHER_SHAPE:-8,1,4,1}" \
    --out-dir "${DATA_DIR}"

if [ -x "${SCRIPT_DIR}/run_operator.sh" ]; then
    echo "[2/3] 调用算子..."
    "${SCRIPT_DIR}/run_operator.sh" "${DATA_DIR}"
elif [ -f "${DATA_DIR}/out.bin" ]; then
    echo "[2/3] 使用已有算子输出: ${DATA_DIR}/out.bin"
else
    echo "[2/3] 跳过真机调用（未提供 run_operator.sh 且无 out.bin）。"
    echo "      请通过推理/训练框架以如下签名调用 gcd123 算子，"
    echo "      并把输出写入 ${DATA_DIR}/out.bin 后重新运行本脚本："
    echo "        self  <- ${DATA_DIR}/self.bin  (float16, ND)"
    echo "        other <- ${DATA_DIR}/other.bin (float16, ND)"
    echo "        out   -> ${DATA_DIR}/out.bin   (float16, ND)"
fi

echo "[3/3] 校验输出..."
OUT_SHAPE="$(cat "${DATA_DIR}/out_shape.txt")"
python3 "${SCRIPT_DIR}/verify_gcd123.py" \
    --out "${DATA_DIR}/out.bin" \
    --golden "${DATA_DIR}/golden_out.bin" \
    --shape "${OUT_SHAPE}"
