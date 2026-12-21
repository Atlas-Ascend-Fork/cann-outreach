#!/usr/bin/env bash
# add_custom 精度验证一键脚本（x86 主机即可运行，无需 NPU）
#
# 流程：
#   1. 调用 gen_data.py 生成随机 float16 输入与参考输出
#   2. 调用 gen_data.py 的比对模式，校验 z.dat（如存在）
#   3. 若无实测 z.dat，提示使用 MSXIT / ATC 推理流程产出后重跑
#
# 用法：
#   ./scripts/run_precision_test.sh [N2 N1]

set -eu

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
N2="${1:-8}"
N1="${2:-256}"
OUTDIR="${SCRIPT_DIR}/../test_data"

echo "== [1/2] generating test data: shape=[${N2}, ${N1}] =="
python3 "${SCRIPT_DIR}/gen_data.py" --shape "${N2}" "${N1}" --outdir "${OUTDIR}"

echo "== [2/2] precision comparison =="
if [ -f "${OUTDIR}/z.dat" ]; then
    python3 "${SCRIPT_DIR}/gen_data.py" --shape "${N2}" "${N1}" --outdir "${OUTDIR}"
else
    echo "NOTE: z.dat not found yet."
    echo "Produce z.dat by running the operator on NPU (e.g. via MSXIT or an"
    echo "ATC-converted model + acl runtime), save it to ${OUTDIR}/z.dat,"
    echo "then re-run this script."
fi