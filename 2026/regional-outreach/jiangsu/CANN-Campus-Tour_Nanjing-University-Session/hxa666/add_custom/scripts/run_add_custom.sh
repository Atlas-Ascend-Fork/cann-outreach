#!/bin/bash
# ============================================================
# run_add_custom.sh — add_custom 算子验证脚本
#
# 步骤：
#   1. 构建算子工程（bash build.sh）
#   2. 生成测试数据（x、y、golden）
#   3. 在已部署算子的环境中运行算子得到 output_z.bin
#   4. 与 golden 逐元素比对，输出 PASS / FAIL
#
# 用法：
#   bash scripts/run_add_custom.sh [N2 N1]
# 示例：
#   bash scripts/run_add_custom.sh 8 16
# ============================================================
set -e

CUR_DIR=$(cd "$(dirname "$0")" && pwd)
PROJ_DIR=$(dirname "${CUR_DIR}")
DATA_DIR="${PROJ_DIR}/build_out/data"

N2=${1:-8}
N1=${2:-16}

echo "[STEP 1/4] Building operator project..."
bash "${PROJ_DIR}/build.sh"

echo "[STEP 2/4] Generating test data with shape [${N2}, ${N1}]..."
python3 "${CUR_DIR}/gen_data.py" --shape "${N2},${N1}" --out "${DATA_DIR}"

echo "[STEP 3/4] Running operator..."
# 说明：算子经 build.sh 产出算子包（build_out/dist）并部署到昇腾环境后，
# 由测试程序加载输入（input_x.bin / input_y.bin）触发 add_custom 算子，
# 并将输出写出为 output_z.bin。可在下方 RUN_CMD 处接入实际运行命令，例如：
#   RUN_CMD="<your test app> --input ${DATA_DIR}/input_x.bin,${DATA_DIR}/input_y.bin --output ${DATA_DIR}/output_z.bin"
RUN_CMD=""
if [ -n "${RUN_CMD}" ]; then
    eval "${RUN_CMD}"
else
    echo "[SKIP] No runtime command configured. Set RUN_CMD to run on device."
    echo "       After obtaining output_z.bin, run step 4 to verify it."
fi

if [ -f "${DATA_DIR}/output_z.bin" ]; then
    echo "[STEP 4/4] Verifying result..."
    python3 "${CUR_DIR}/verify_result.py" \
        --output "${DATA_DIR}/output_z.bin" \
        --golden "${DATA_DIR}/golden.bin"
else
    echo "[INFO] output_z.bin not found, verification skipped."
fi
