#!/bin/bash
# Relu 算子端到端验证脚本
# 用法: ./scripts/run.sh <算子可执行/调用程序> [N4 N3 N2 N1]
# 说明: 1) 生成输入数据  2) 调用算子程序  3) 用 verify.py 比对结果
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OP_BIN="${1:-${PROJ_DIR}/build_out/relu_test}"
SHAPE_ARGS=("${@:2}")

if [ ! -x "${OP_BIN}" ]; then
    echo "[INFO] op binary not found or not executable: ${OP_BIN}"
    echo "[INFO] 只生成数据; 编译并运行算子后再次执行本脚本即可完成比对。"
fi

echo "[1/2] 生成输入数据..."
if [ "${#SHAPE_ARGS[@]}" -eq 4 ]; then
    python3 "${SCRIPT_DIR}/gen_data.py" "${SHAPE_ARGS[@]}"
else
    python3 "${SCRIPT_DIR}/gen_data.py"
fi

if [ -x "${OP_BIN}" ]; then
    echo "[2/2] 运行算子..."
    "${OP_BIN}"
    OUT_BIN="${PROJ_DIR}/data/output_y.bin"
    if [ -f "${OUT_BIN}" ]; then
        python3 "${SCRIPT_DIR}/verify.py" "${OUT_BIN}" "${SHAPE_ARGS[@]}"
    else
        echo "[WARN] 未找到输出文件 ${OUT_BIN}, 跳过比对"
    fi
fi
