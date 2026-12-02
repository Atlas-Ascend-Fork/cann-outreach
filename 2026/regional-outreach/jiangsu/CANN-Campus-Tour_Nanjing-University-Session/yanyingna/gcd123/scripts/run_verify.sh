#!/bin/bash
# gcd123 算子验证入口脚本
# 用法：bash scripts/run_verify.sh [输出数据文件]
# 说明：
#   1) 生成随机 float16 输入与参考结果（输入 shape 可在 verify_gcd123.py 中调整）；
#   2) 若提供算子输出数据文件路径，则与参考结果比对并报告 PASS/FAIL。
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -d "$SCRIPT_DIR" ]; then
    echo "[ERROR] scripts 目录不存在" >&2
    exit 1
fi

python3 "$SCRIPT_DIR/verify_gcd123.py" "$@"
