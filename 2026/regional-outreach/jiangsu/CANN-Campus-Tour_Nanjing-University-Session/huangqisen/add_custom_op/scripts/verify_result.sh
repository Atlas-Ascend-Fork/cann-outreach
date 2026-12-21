#!/bin/bash
# =============================================================================
# add_custom 算子结果校验脚本
# 功能：比对算子输出与期望结果
# 用法：bash scripts/verify_result.sh [tolerance]
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUTPUT_DIR="${PROJECT_ROOT}/output"

TOLERANCE=${1:-1e-3}

echo "=========================================="
echo " add_custom 结果校验"
echo " 容差: ${TOLERANCE}"
echo "=========================================="

python3 - <<EOF
import numpy as np
import os
import sys

output_dir = "${OUTPUT_DIR}"
tolerance = ${TOLERANCE}

z_expected_path = os.path.join(output_dir, "z_expected.bin")
z_actual_path = os.path.join(output_dir, "z_actual.bin")

if not os.path.exists(z_expected_path):
    print("[ERROR] 未找到 z_expected.bin，请先生成测试数据")
    sys.exit(1)

if not os.path.exists(z_actual_path):
    print("[ERROR] 未找到 z_actual.bin，请先执行算子")
    sys.exit(1)

z_expected = np.fromfile(z_expected_path, dtype=np.float16)
z_actual = np.fromfile(z_actual_path, dtype=np.float16)

if z_expected.shape != z_actual.shape:
    print(f"[ERROR] shape 不匹配: expected {z_expected.shape}, actual {z_actual.shape}")
    sys.exit(1)

diff = np.abs(z_expected.astype(np.float32) - z_actual.astype(np.float32))
max_diff = np.max(diff)
mean_diff = np.mean(diff)

print(f"[INFO] max_diff: {max_diff}")
print(f"[INFO] mean_diff: {mean_diff}")

if max_diff <= tolerance:
    print("[PASS] 结果校验通过")
else:
    print(f"[FAIL] 结果校验失败: max_diff={max_diff} > tolerance={tolerance}")
    sys.exit(1)
EOF

echo "=========================================="
echo " 校验完成"
echo "=========================================="