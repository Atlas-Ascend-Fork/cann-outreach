#!/usr/bin/env bash
# run_verify.sh — gcd123 端到端验证辅助脚本（数据生成 + 提示执行 + 结果校验）
# 用法: bash run_verify.sh [self_shape] [other_shape]
set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SELF_SHAPE=${1:-4,3,2,2}
OTHER_SHAPE=${2:-4,1,2,1}

echo "[INFO] 生成测试数据 self=${SELF_SHAPE}, other=${OTHER_SHAPE}"
python3 ${SCRIPT_DIR}/gen_data.py ${SELF_SHAPE} ${OTHER_SHAPE}

echo "[INFO] 数据已就绪。请将 scripts/data/input_self.npy 与 input_other.npy 上传/加载后"
echo "       通过 acl_onnx/单算子调用方式执行 gcd123 算子，得到输出 out.npy，再执行:"
echo "       python3 ${SCRIPT_DIR}/verify_result.py <out.npy>"
