#!/usr/bin/env bash
# Relu算子部署脚本：安装算子包并提示环境变量设置
# 前置条件：已执行 scripts/build.sh 生成 build/custom_opp_*.run
set -euo pipefail
cd "$(dirname "$0")/.."

RUN_FILE="$(ls build/custom_opp_*.run 2>/dev/null | head -n 1 || true)"
if [[ -z "${RUN_FILE}" ]]; then
    echo "错误: 未找到 build/custom_opp_*.run，请先执行 bash scripts/build.sh"
    exit 1
fi

bash "${RUN_FILE}"

echo "部署完成。请在当前终端设置单算子API库路径："
echo "export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:\${LD_LIBRARY_PATH}"
echo "验证: bash scripts/test.sh"
