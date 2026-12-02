#!/bin/bash
# test.sh — 使用 msopst 对 Relu 算子执行 ST 测试（需先完成部署）
# 用法：bash test.sh [SOC_VERSION]
set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

SOC_VERSION=${1:-ascend910b1}

# 检查 CANN 环境与测试工具
if ! command -v msopst >/dev/null 2>&1; then
    echo "[ERROR] 未找到 msopst 工具，请确认已安装 CANN Toolkit 并 source 环境变量"
    exit 1
fi

# 检查测试用例文件
ST_CASES_FILE="${PROJECT_ROOT}/scripts/Relu_st.json"
if [ ! -f "${ST_CASES_FILE}" ]; then
    echo "[ERROR] 未找到测试用例文件：${ST_CASES_FILE}"
    exit 1
fi

echo "[INFO] 开始执行 ST 测试，目标芯片：${SOC_VERSION}"
msopst run -i "${ST_CASES_FILE}" -soc_version "${SOC_VERSION}" \
    -out "${PROJECT_ROOT}/build_out/st_out"

echo "[INFO] ST 测试执行完成，结果见 build_out/st_out 目录"
