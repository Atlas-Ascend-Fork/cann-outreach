#!/usr/bin/env bash
# =============================================================================
# AddCustom 算子一键验证脚本
#
#   流程:
#     1) 调用 build.sh 构建算子
#     2) 运行 Python 数值验证（scripts/test_add_custom.py）
#
#   用法:
#     ./scripts/verify.sh [arch]
#     arch : 目标架构，默认 ascend910b
#
#   前置条件:
#     已安装 CANN 并 source set_env.sh；已安装 Ascend 版 PyTorch（验证阶段）
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
ARCH="${1:-ascend910b}"

echo "[verify] 步骤 1/2：构建算子（arch=${ARCH}）"
bash "${ROOT_DIR}/build.sh" "${ARCH}"

echo ""
echo "[verify] 步骤 2/2：运行数值验证"
python3 "${SCRIPT_DIR}/test_add_custom.py" --arch "${ARCH}"

echo ""
echo "[verify] 全部完成。"
