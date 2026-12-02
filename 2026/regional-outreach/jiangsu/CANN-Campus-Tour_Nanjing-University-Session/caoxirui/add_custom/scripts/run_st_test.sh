#!/bin/bash
# ===========================================================================
# run_st_test.sh —— AddCustom 算子 ST（System Test）测试脚本
#
# 使用 CANN 软件包自带的 msopst 工具，基于 add_custom_case.json 用例文件
# 在昇腾 AI 处理器上生成并执行 AddCustom 算子的 ST 测试，自动比对 NPU 输出
# 与 CPU 参考结果。
#
# 前置条件：
#   1. 已安装 CANN 软件包；
#   2. 已执行 ./build.sh 完成算子编译，并将生成的 custom_opp_*.run
#      安装包部署到当前环境算子库（见 README.md “验证方法”一节）；
#   3. 本机存在可用的昇腾 AI 处理器（npu-smi info 可查询）。
#
# 用法：
#   bash scripts/run_st_test.sh [-s <soc_version>]
#
#   -s  昇腾 AI 处理器型号，默认 Ascend910B（请通过 npu-smi info 查询实际型号）
# ===========================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)

# ---------------------------------------------------------------------------
# 1. 解析参数：昇腾 AI 处理器型号
# ---------------------------------------------------------------------------
SOC_VERSION="Ascend910B"
while getopts "s:" opt; do
    case ${opt} in
        s) SOC_VERSION=${OPTARG} ;;
        *) echo "[ERROR] 未知参数: -${opt}" ; exit 1 ;;
    esac
done

# ---------------------------------------------------------------------------
# 2. 确定 CANN 软件包路径并配置 msopst 依赖的环境变量
# ---------------------------------------------------------------------------
CANN_PATH="${ASCEND_HOME:-${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
if [ ! -d "${CANN_PATH}" ]; then
    echo "[ERROR] 未找到 CANN 软件包路径: ${CANN_PATH}"
    echo "        请设置 ASCEND_HOME 环境变量指向 CANN 安装目录。"
    exit 1
fi

# msopst 生成测试用例所依赖的环境变量（请根据实际安装路径调整）
export DDK_PATH="${CANN_PATH}"
export NPU_HOST_LIB="${CANN_PATH}/runtime/lib64/stub"

MSOPST_DIR="${CANN_PATH}/python/site-packages/bin"
if [ ! -x "${MSOPST_DIR}/msopst" ]; then
    echo "[ERROR] 未找到 msopst 工具: ${MSOPST_DIR}/msopst"
    exit 1
fi

# ---------------------------------------------------------------------------
# 3. 生成并执行 ST 测试用例
#    -i : 测试用例定义文件（*.json）
#    -s : 昇腾 AI 处理器型号
#    -o : 生成文件所在路径
# ---------------------------------------------------------------------------
OUTPUT_DIR="${PROJECT_DIR}/build_out/st_test"
mkdir -p "${OUTPUT_DIR}"

cd "${MSOPST_DIR}"
./msopst run \
    -i "${SCRIPT_DIR}/add_custom_case.json" \
    -soc "${SOC_VERSION}" \
    -out "${OUTPUT_DIR}"

echo "[INFO] ST 测试执行完成，详细结果见 ${OUTPUT_DIR} 下的 st_report.json。"
