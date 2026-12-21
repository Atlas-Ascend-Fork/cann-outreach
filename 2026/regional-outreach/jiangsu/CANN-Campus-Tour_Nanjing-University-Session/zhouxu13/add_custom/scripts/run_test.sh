#!/usr/bin/env bash
# add_custom 算子验证入口脚本
#
# 流程：生成测试数据 -> 在 NPU 上执行算子 -> 与 CPU 参考结果比对
# 前置条件：
#   1. 已执行 build.sh 完成算子编译，且输出目录存在 add_custom.so 等产物
#   2. 已安装 CANN Toolkit 并可用 npu-smi 查看设备
#   3. Python3 环境已安装 numpy
#
# 用法：
#   bash scripts/run_test.sh [--shape N2 N1] [--outdir output]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SHAPE=("1024" "512")
OUTDIR="${PROJECT_ROOT}/output"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --shape)
            SHAPE=("$2" "$3")
            shift 3
            ;;
        --outdir)
            OUTDIR="$2"
            shift 2
            ;;
        *)
            echo "unknown option: $1" >&2
            exit 1
            ;;
    esac
done

echo "[1/3] generating test data (shape=[${SHAPE[0]}, ${SHAPE[1]}, fp16 ND)"
python3 "${SCRIPT_DIR}/gen_data.py" --shape "${SHAPE[0]}" "${SHAPE[1]}" --outdir "${OUTDIR}"

echo "[2/3] running add_custom on NPU"
# 通过 CANN 单算子执行工具运行（ait_run / npu_single_op 等工具名随 CANN 版本而异，
# 若本机工具名不同，请替换为对应命令，输入输出均为 ND 连续 fp16 bin）
if command -v ait_run >/dev/null 2>&1; then
    ait_run --model="${PROJECT_ROOT}/build/add_custom_host.so" \
        --kernel_name="add_custom" \
        --input="${OUTDIR}/x.bin" --input="${OUTDIR}/y.bin" \
        --output="${OUTDIR}/z.bin" \
        --input_shape="${SHAPE[0]},${SHAPE[1]};${SHAPE[0]},${SHAPE[1]}" \
        --output_shape="${SHAPE[0]},${SHAPE[1]}" \
        --dtype="float16" --format="ND"
elif command -v npu-smi >/dev/null 2>&1; then
    echo "WARN: ait_run not found; place your single-op execution command here." >&2
    echo "      expected output: ${OUTDIR}/z.bin" >&2
    exit 2
else
    echo "ERROR: neither ait_run nor npu-smi available; NPU execution step skipped." >&2
    exit 2
fi

echo "[3/3] verifying result against CPU reference"
python3 "${SCRIPT_DIR}/verify_result.py" --z "${OUTDIR}/z.bin" --ref "${OUTDIR}/z_ref.bin"

echo "add_custom verification finished."
