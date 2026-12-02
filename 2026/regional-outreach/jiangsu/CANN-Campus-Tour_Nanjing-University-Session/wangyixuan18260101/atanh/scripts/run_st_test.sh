#!/bin/bash
# =============================================================================
# run_st_test.sh —— Atanh 算子 ST（系统测试）脚本
#
# 前置条件：
#   1. 已 source CANN 的 set_env.sh（msopst 可用）；
#   2. 算子已通过本工程编译并安装为自定义算子包（custom_opp_*.run），
#      即 msopst 框架能查询到 OpType 为 Atanh 的算子；
#   3. 当前环境有可用昇腾 NPU（上板验证）。
#
# 用法：
#   bash scripts/run_st_test.sh                     # 使用默认 case 与 SoC
#   bash scripts/run_st_test.sh Ascend910B1         # 指定 SoC 型号
#   bash scripts/run_st_test.sh Ascend910B1 my.json # 指定 case 文件
#
# 说明：ST 比对基准由 msopst 侧提供；若需完全独立复核，可对结果目录中的
#       input_0.bin / output_0.bin 执行 scripts/verify_result.py check（见 STEP 3）。
# =============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SOC_VERSION="${1:-Ascend910B1}"
CASE_FILE="${2:-${SCRIPT_DIR}/atanh_case.json}"
OUT_DIR="${SCRIPT_DIR}/st_output"

echo "=============================================================="
echo " Atanh 算子 ST 测试"
echo "   SoC      : ${SOC_VERSION}"
echo "   case 文件: ${CASE_FILE}"
echo "   输出目录 : ${OUT_DIR}"
echo "=============================================================="

if [ ! -f "${CASE_FILE}" ]; then
    echo "[ERROR] 未找到 case 文件: ${CASE_FILE}"
    exit 1
fi

# ---- 定位 msopst -----------------------------------------------------------
MSOPST_BIN=""
if command -v msopst >/dev/null 2>&1; then
    MSOPST_BIN="$(command -v msopst)"
else
    CANN_HOME="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}"
    if [ -x "${CANN_HOME}/python/site-packages/bin/msopst" ]; then
        MSOPST_BIN="${CANN_HOME}/python/site-packages/bin/msopst"
    fi
fi

if [ -z "${MSOPST_BIN}" ]; then
    echo "[ERROR] 未找到 msopst，请先 source CANN 的 set_env.sh"
    exit 1
fi
echo "[INFO] msopst: ${MSOPST_BIN}"

mkdir -p "${OUT_DIR}"

# ---- 执行 ST ---------------------------------------------------------------
echo ""
echo "[STEP 1] 运行 msopst"
"${MSOPST_BIN}" run -i "${CASE_FILE}" -soc "${SOC_VERSION}" -out "${OUT_DIR}"
RC=$?
if [ "${RC}" -ne 0 ]; then
    echo "[ERROR] msopst 执行失败（退出码 ${RC}），请检查算子是否已安装、SoC 型号是否正确。"
    exit "${RC}"
fi

# ---- 输出结果摘要 ----------------------------------------------------------
echo ""
echo "[STEP 2] 结果汇总"
LATEST_DIR=$(find "${OUT_DIR}" -maxdepth 2 -type d -name "*_*" 2>/dev/null | sort | tail -n 1)
if [ -n "${LATEST_DIR}" ] && [ -d "${LATEST_DIR}" ]; then
    echo "[INFO] 结果目录: ${LATEST_DIR}"
    find "${LATEST_DIR}" -name "result*.txt" -print 2>/dev/null | while read -r f; do
        echo "---- ${f} ----"
        cat "${f}"
    done
    # 优先使用 msopst 生成的精度比对报告
    if [ -f "${LATEST_DIR}/st_report.json" ]; then
        echo "[INFO] 精度比对报告: ${LATEST_DIR}/st_report.json"
    fi
else
    echo "[WARN] 未定位到结果目录，请手动查看 ${OUT_DIR}"
fi

# ---- 用 numpy 独立复核（bin 数据存在时） ------------------------------------
echo ""
echo "[STEP 3] numpy 独立复核（可选）"
FIRST_DIR=$(find "${OUT_DIR}" -maxdepth 2 -type d -name "Test_Atanh_*" 2>/dev/null | sort | head -n 1)
if [ -n "${FIRST_DIR}" ] && command -v python3 >/dev/null 2>&1; then
    if [ -f "${FIRST_DIR}/input_0.bin" ] && [ -f "${FIRST_DIR}/output_0.bin" ]; then
        # 注意：--shape 需与所选用例的 shape 一致，默认第一个用例 [2, 3, 4, 5]
        python3 "${SCRIPT_DIR}/verify_result.py" check \
            --x "${FIRST_DIR}/input_0.bin" \
            --out "${FIRST_DIR}/output_0.bin" \
            --shape 2 3 4 5
    else
        echo "[WARN] 结果目录中未找到 input_0.bin / output_0.bin，跳过 numpy 复核。"
    fi
else
    echo "[WARN] 未找到结果数据目录或 python3，跳过 numpy 复核。"
fi

echo ""
echo "[DONE] ST 流程结束，请以结果目录中的 result 文件为准。"
