#!/bin/bash
# gcd123 算子本地辅助验证脚本
# 功能：1) 生成测试数据与期望输出；2) 对已有算子输出文件做比对。
# 说明：完整链路验证（编译出的算子真实上卡执行）需在装有 CANN Toolkit
#       的昇腾环境中按 README.md 的"验证方法"章节执行。
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${SCRIPT_DIR}/data"

rm -rf "${DATA_DIR}"
mkdir -p "${DATA_DIR}"

echo "[1/2] 生成测试数据 (self: 2x1x4x1, other: 1x2x1x4)"
python3 "${SCRIPT_DIR}/gen_data.py" \
    --self-shape 2 1 4 1 \
    --other-shape 1 2 1 4 \
    --out-dir "${DATA_DIR}"

echo "[2/2] 提示：算子执行完成后，将输出文件与期望比对："
echo "  python3 ${SCRIPT_DIR}/verify_result.py --out <算子输出out.bin> --expected ${DATA_DIR}/expected.bin"
