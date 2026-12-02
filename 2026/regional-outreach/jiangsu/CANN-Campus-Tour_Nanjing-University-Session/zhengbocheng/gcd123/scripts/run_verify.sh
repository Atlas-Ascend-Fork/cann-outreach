#!/usr/bin/env bash
# ============================================================================
# Gcd123 算子算法验证入口（CPU 参考验证，无需 Ascend 环境）
#
# 用法：
#   ./scripts/run_verify.sh
# 等价于：
#   python3 scripts/verify_gcd123.py
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 "${SCRIPT_DIR}/verify_gcd123.py" "$@"
