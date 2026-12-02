#!/usr/bin/env bash
# 一键自检：结构合规 + 关键代码 + 测试数据（不编译、不跑 NPU）
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "${PROJECT_DIR}"

PY="${PYTHON:-python3}"
command -v "${PY}" >/dev/null 2>&1 || PY=python

echo "== 1/3 结构自检 =="
"${PY}" scripts/check_project.py .

echo
echo "== 2/3 源码关键点 =="
grep -q -E '\b(Rsqrt|vrsqrt)\b' op_kernel/*.cpp op_kernel/*.h && \
    echo "PASS op_kernel 使用向量化指令（Rsqrt / vrsqrt）"
grep -q 'GET_TILING_DATA' op_kernel/*.cpp && echo "PASS kernel 读取 TilingData"
grep -q 'IMPL_OP_INFERSHAPE' op_host/*.cpp && echo "PASS op_host 注册 InferShape（原位：输出=输入）"
grep -q 'IMPL_OP_OPTILING' op_host/*.cpp && echo "PASS op_host 注册 Tiling"

echo
echo "== 3/3 生成测试数据（写系统临时目录）=="
"${PY}" scripts/gen_data.py --shape 2 3 8 16 --seed 0

echo
echo "自检通过。提交前请执行：bash build.sh clean"
