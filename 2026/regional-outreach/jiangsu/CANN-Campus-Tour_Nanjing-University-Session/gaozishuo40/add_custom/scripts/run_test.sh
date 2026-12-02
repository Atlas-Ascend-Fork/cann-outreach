#!/bin/bash
# add_custom 算子验证脚本
# 流程：编译算子工程 -> 部署算子包 -> 使用 msOpST 执行 ST 测试用例
# 用法：./scripts/run_test.sh [SOC版本]
#   例：./scripts/run_test.sh ascend910b3

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJ_DIR=$(dirname "${SCRIPT_DIR}")
SOC_VERSION="${1:-${ASCEND_SOC_SERIES:-ascendxxx}}"   # 默认 ascendxxx，请按实际型号替换
ST_OUT_DIR="${PROJ_DIR}/st_out"

# 1. 编译算子工程
echo "==> [1/3] 编译算子工程"
bash "${PROJ_DIR}/build.sh" "${SOC_VERSION}"

# 2. 部署算子安装包到当前环境
echo "==> [2/3] 部署算子安装包"
RUN_PKG=$(ls "${PROJ_DIR}"/build_out/custom_opp_*.run 2>/dev/null | head -n 1)
if [ -z "${RUN_PKG}" ]; then
    echo "错误：未找到编译产物 build_out/custom_opp_*.run"
    exit 1
fi
chmod +x "${RUN_PKG}"
"${RUN_PKG}"

# 3. 使用 msOpST 执行 ST 测试用例（AddCustom_case.json，shape [8, 2048]，float16）
echo "==> [3/3] 执行 msOpST 测试用例"
MSOPST_BIN=$(find /usr/local/Ascend -name msopst -type f 2>/dev/null | head -n 1)
if [ -z "${MSOPST_BIN}" ]; then
    echo "错误：未找到 msOpST 工具，请确认已安装 CANN 开发套件并加载环境变量"
    exit 1
fi
"${MSOPST_BIN}" run -i "${SCRIPT_DIR}/AddCustom_case.json" -soc "${SOC_VERSION}" -out "${ST_OUT_DIR}"

echo "==> 验证完成，测试报告位于：${ST_OUT_DIR}/ 下最新目录中的 st_report.json"
