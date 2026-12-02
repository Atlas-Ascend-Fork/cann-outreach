#!/usr/bin/env bash
# =============================================================================
# InplaceRsqrt 一键验证脚本
#
# 流程: 环境自检 -> 构建算子包 -> 编译验证程序 -> 运行验证
#
# 用法:
#   bash scripts/run_test.sh               # 全流程 (含算子构建)
#   bash scripts/run_test.sh --no-rebuild  # 跳过算子构建 (build/ 已存在时)
#
# 返回码: 0 = 验证通过; 非 0 = 环境/构建/验证失败
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REBUILD=1
[[ "${1:-}" == "--no-rebuild" ]] && REBUILD=0

echo "================ 1/4 环境自检 ================"
bash "${SCRIPT_DIR}/check_env.sh"
echo

echo "================ 2/4 构建算子包 ================"
if [[ ${REBUILD} -eq 1 || ! -d "${ROOT_DIR}/build" ]]; then
    bash "${ROOT_DIR}/build.sh"
else
    echo "[run_test] 跳过算子构建 (--no-rebuild 且 build/ 已存在)"
fi
echo

echo "================ 3/4 编译验证程序 ================"
bash "${SCRIPT_DIR}/build_test.sh"
echo

echo "================ 4/4 运行验证 ================"
"${ROOT_DIR}/build/inplacersqrt_test"

echo
echo "[run_test] 全部完成: InplaceRsqrt 功能验证通过。"
