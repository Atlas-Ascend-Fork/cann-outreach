#!/usr/bin/env bash
# =============================================================================
# run_test.sh — 一键运行 add_custom 算子功能验证
#
# 功能：
#   1. 校验 CANN 环境
#   2. 检查算子包是否已构建（未构建则提示先执行 build.sh）
#   3. 调用 scripts/test_add_custom.py 执行 NPU 验证
#
# 用法：
#   bash scripts/run_test.sh                 # 默认 shape 4x8
#   bash scripts/run_test.sh --shape 16,128  # 指定 shape
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_PKG="${PROJECT_ROOT}/build/pkg/add_custom"

# -----------------------------------------------------------------------------
# 1. CANN 环境
# -----------------------------------------------------------------------------
if [[ -z "${ASCEND_HOME_PATH:-}" && -z "${ASCEND_TOOLKIT_HOME:-}" ]]; then
    echo "[run_test.sh] ERROR: CANN 环境未加载。"
    echo "[run_test.sh] 请先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

# -----------------------------------------------------------------------------
# 2. 检查算子包是否已构建
# -----------------------------------------------------------------------------
if [[ ! -f "${BUILD_PKG}/kernel/add_custom_kernel.o" ]]; then
    echo "[run_test.sh] 警告: 未检测到算子包 ${BUILD_PKG}。"
    echo "[run_test.sh] 请先构建: bash build.sh"
    echo "[run_test.sh] 并安装: cp -r ${BUILD_PKG} \${ASCEND_HOME_PATH}/opp/vendors/"
fi

# -----------------------------------------------------------------------------
# 3. 执行验证脚本
# -----------------------------------------------------------------------------
cd "${PROJECT_ROOT}"
python3 "${SCRIPT_DIR}/test_add_custom.py" "$@"
