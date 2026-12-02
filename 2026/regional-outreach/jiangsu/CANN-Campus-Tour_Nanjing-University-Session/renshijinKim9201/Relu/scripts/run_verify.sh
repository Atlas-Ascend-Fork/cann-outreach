#!/bin/bash
# =============================================================================
# run_verify.sh —— Relu 算子验证入口（纯离线，不需要 NPU）
#
# 分两级验证：
#   第 1 级（离线，必跑）：校验分核 / 分块 / 搬运策略
#       python3 simulate_tiling.py
#   第 2 级（离线，必跑）：生成测试数据，得到 input_x.bin / golden_y.bin
#       python3 gen_data.py
#   第 3 级（上板后）：用 scripts/test_aclnn_relu.cpp 跑出 output_y.bin 后比对
#       python3 verify_result.py --golden golden_y.bin --actual output_y.bin
#
# 用法：
#   bash scripts/run_verify.sh              # 用默认 shape 2,3,5,7
#   bash scripts/run_verify.sh 2,3,5,7      # 指定 4 维 shape
#   bash scripts/run_verify.sh 2,3,5,7 out.bin   # 顺便比对已有的算子输出
# =============================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
SHAPE=${1:-2,3,5,7}
ACTUAL=${2:-}
DATA_DIR="${PROJECT_DIR}/build_out/testdata"

echo "==============================================================="
echo " Relu 算子验证"
echo "   shape   : ${SHAPE}"
echo "   数据目录: ${DATA_DIR}"
echo "==============================================================="

# -----------------------------------------------------------------------------
# 1. 分核 / 分块 / 搬运策略校验
# -----------------------------------------------------------------------------
echo
echo "---- [1/3] 分核 / 分块策略校验 ----"
python3 "${SCRIPT_DIR}/simulate_tiling.py" --shape "${SHAPE}"

# -----------------------------------------------------------------------------
# 2. 生成测试数据
# -----------------------------------------------------------------------------
echo
echo "---- [2/3] 生成测试数据 ----"
python3 "${SCRIPT_DIR}/gen_data.py" --shape "${SHAPE}" --outdir "${DATA_DIR}"

# -----------------------------------------------------------------------------
# 3. 比对（可选）
# -----------------------------------------------------------------------------
echo
echo "---- [3/3] 结果比对 ----"
if [ -n "${ACTUAL}" ] && [ -f "${ACTUAL}" ]; then
    python3 "${SCRIPT_DIR}/verify_result.py" \
        --golden "${DATA_DIR}/golden_y.bin" \
        --actual "${ACTUAL}"
else
    echo "未提供算子输出文件，跳过比对。"
    echo "上板跑完后执行："
    echo "  python3 ${SCRIPT_DIR}/verify_result.py \\"
    echo "      --golden ${DATA_DIR}/golden_y.bin --actual <你的 output_y.bin>"
fi

echo
echo "验证流程结束。"
