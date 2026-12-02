#!/bin/bash
# ---------------------------------------------------------------------------
# gcd123 打包部署：基于 msopgen 生成完整算子工程并编译出 custom_opp 包
#
# 前置：CANN 环境已就绪（msopgen 在 CANN 的 bin 目录下）
# 用法：
#   bash scripts/gen_project.sh                      # 默认 ai_core + Ascend910B1
#   bash scripts/gen_project.sh ai_core Ascend310P3  # 自定义算子类型与 SoC
# ---------------------------------------------------------------------------
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OP_TYPE="ai_core"
SOC_VERSION="${2:-Ascend910B1}"
OUT_DIR="${PROJECT_DIR}/gcd123_project"

# 定位 msopgen
if [ -z "${ASCEND_HOME_PATH}" ]; then
    for p in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/ascend-toolkit; do
        [ -d "${p}" ] && export ASCEND_HOME_PATH="${p}" && break
    done
fi
command -v msopgen >/dev/null 2>&1 || PATH="${ASCEND_HOME_PATH}/bin:${PATH}"
command -v msopgen >/dev/null 2>&1 || { echo "错误：未找到 msopgen，请先 source CANN 的 set_env.sh。"; exit 1; }

echo "==> 1/3 生成工程（${OP_TYPE} / ${SOC_VERSION}）..."
rm -rf "${OUT_DIR}"
msopgen gen -i "${PROJECT_DIR}/gcd123.json" -f "${OP_TYPE}" -c "${SOC_VERSION}" -out "${OUT_DIR}"

echo "==> 2/3 拷贝源码..."
cp "${PROJECT_DIR}"/op_host/*.cpp "${PROJECT_DIR}"/op_host/*.h "${OUT_DIR}/op_host/"
cp "${PROJECT_DIR}"/op_kernel/*.cpp "${OUT_DIR}/op_kernel/"

echo "==> 3/3 编译打包..."
cd "${OUT_DIR}" && bash build.sh

echo "==> 完成。安装包位于 ${OUT_DIR}/build_out 下的 custom_opp_*.run"
echo "    部署：./custom_opp_*.run 安装后即可在推理/训练脚本中调用 Gcd123 算子。"
