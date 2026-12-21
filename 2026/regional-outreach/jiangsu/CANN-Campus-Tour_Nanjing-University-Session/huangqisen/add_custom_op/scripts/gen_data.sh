#!/bin/bash
# =============================================================================
# add_custom 算子数据生成脚本
# 功能：生成随机测试数据用于算子验证
# 用法：bash scripts/gen_data.py
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUTPUT_DIR="${PROJECT_ROOT}/output"

mkdir -p "${OUTPUT_DIR}"

N2=${1:-128}
N1=${2:-128}

echo "[INFO] 生成测试数据: [${N2}, ${N1}]"

python3 - <<EOF
import numpy as np
import os

N2 = ${N2}
N1 = ${N1}
output_dir = "${OUTPUT_DIR}"

np.random.seed(42)
x = np.random.randn(N2, N1).astype(np.float16)
y = np.random.randn(N2, N1).astype(np.float16)
z_expected = x + y

x.tofile(os.path.join(output_dir, "x_npu.bin"))
y.tofile(os.path.join(output_dir, "y_npu.bin"))
z_expected.tofile(os.path.join(output_dir, "z_expected.bin"))

print(f"[INFO] x shape: {x.shape}, dtype: {x.dtype}")
print(f"[INFO] y shape: {y.shape}, dtype: {y.dtype}")
print(f"[INFO] z_expected shape: {z_expected.shape}, dtype: {z_expected.dtype}")
print(f"[INFO] 数据已保存到 ${output_dir}")
EOF

echo "[INFO] 数据生成完成"