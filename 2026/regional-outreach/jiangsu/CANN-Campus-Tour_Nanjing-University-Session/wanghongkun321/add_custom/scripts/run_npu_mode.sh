#!/usr/bin/env bash
# =============================================================================
# NPU 模式一键验证脚本（需真实昇腾 NPU 环境）
#
# 流程: 编译安装算子包 -> 生成数据并由 msit 调用算子 -> 与黄金结果比对
#
# 用法: bash scripts/run_npu_mode.sh [input_shape] [soc_version] [device_id]
#       例如: bash scripts/run_npu_mode.sh 2048,1024 Ascend910B 0
#
# 前置条件:
#   1. 已 source CANN 环境（set_env.sh），并 export ASCEND_CUSTOM_OPP_PATH
#   2. 已安装 msit（pip install msit）与 numpy
#   3. 环境中存在可用 NPU 设备
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
DATA_DIR="${SCRIPT_DIR}/data"
INPUT_SHAPE="${1:-2048,1024}"
SOC_VERSION_MSIT="${2:-Ascend910B}"   # msit 侧芯片型号写法
DEVICE_ID="${3:-0}"

echo "== [1/2] 编译并安装算子包（NPU 模式） =="
bash "${PROJECT_ROOT}/build.sh"

echo ""
echo "== [2/2] msit 调用 add_custom 算子并比对黄金结果 =="
python3 "${SCRIPT_DIR}/msit_add_custom.py" \
    --input_shape "${INPUT_SHAPE}" \
    --soc_version "${SOC_VERSION_MSIT}" \
    --device_id "${DEVICE_ID}" \
    --output_path "${DATA_DIR}"

echo ""
echo "验证流程全部完成，数据与结果文件位于: ${DATA_DIR}"
