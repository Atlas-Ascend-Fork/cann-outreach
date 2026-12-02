#!/usr/bin/env bash
# =============================================================================
# CPU 调试模式一键验证脚本（无需 NPU 环境）
#
# 流程: 编译 CPU 调试程序 -> 生成测试数据 -> 运行 add_custom 算子 -> 比对结果
#
# 用法: bash scripts/run_cpu_mode.sh [input_shape]
#       例如: bash scripts/run_cpu_mode.sh 2048,1024
#
# 依赖: g++（支持 C++17）、cmake、python3 + numpy、CANN 头文件（Ascend C）
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
DATA_DIR="${SCRIPT_DIR}/data"
INPUT_SHAPE="${1:-2048,1024}"

echo "== [1/4] 编译 CPU 调试程序 =="
bash "${PROJECT_ROOT}/build.sh" cpu

echo ""
echo "== [2/4] 生成测试数据 (shape=${INPUT_SHAPE}, dtype=float16) =="
python3 "${SCRIPT_DIR}/gen_data.py" --shape "${INPUT_SHAPE}" --output_path "${DATA_DIR}"

echo ""
echo "== [3/4] 运行 add_custom 算子（CPU 调试模式，自动比对黄金结果） =="
"${PROJECT_ROOT}/build_cpu/add_custom_cpu" \
    "${DATA_DIR}/x.bin" \
    "${DATA_DIR}/y.bin" \
    "${DATA_DIR}/z_actual.bin" \
    "${DATA_DIR}/z_golden.bin"

echo ""
echo "== [4/4] 独立脚本二次比对 =="
python3 "${SCRIPT_DIR}/compare_outputs.py" "${DATA_DIR}/z_actual.bin" "${DATA_DIR}/z_golden.bin"
