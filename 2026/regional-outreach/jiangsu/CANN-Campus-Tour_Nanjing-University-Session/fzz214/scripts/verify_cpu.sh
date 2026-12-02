#!/bin/bash
# ---------------------------------------------------------------------------
# gcd123 CPU 逻辑验证：编译并运行核心逻辑比对测试（无需 CANN 环境，仅需 g++）
# 用法：bash scripts/verify_cpu.sh
# ---------------------------------------------------------------------------
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

command -v g++ >/dev/null 2>&1 || { echo "错误：未找到 g++。"; exit 1; }

echo "==> 编译验证程序..."
g++ -O2 -std=c++14 -o "${PROJECT_DIR}/test/verify_gcd123" "${PROJECT_DIR}/test/verify_gcd123.cpp"

echo "==> 运行验证..."
"${PROJECT_DIR}/test/verify_gcd123"
