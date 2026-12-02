#!/bin/bash
# add_custom 验证辅助脚本：生成测试数据 + 校验说明
# 用法: bash scripts/run_verify.sh [N2] [N1]
set -e

N2="${1:-8}"
N1="${2:-2048}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "[INFO] 生成测试数据 shape=($N2,$N1) dtype=float16 ..."
python3 "$SCRIPT_DIR/add_custom_test.py" "$N2" "$N1"

echo "[INFO] 数据生成完成。"
echo "后续在 Ascend 环境执行算子后，将输出 z 与 scripts/output/z_golden.bin 比对："
echo "  python3 -c \"import numpy as np; z=np.fromfile('z.bin',dtype=np.float16); g=np.fromfile('scripts/output/z_golden.bin',dtype=np.float16); print('PASS' if np.allclose(z,g,rtol=1e-3,atol=1e-3) else 'FAIL')\""
