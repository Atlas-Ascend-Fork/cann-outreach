#!/bin/bash
# ==============================================================================
# scripts/build_and_test.sh - add_custom 算子一键编译 + 仿真验证脚本
# 用法：./scripts/build_and_test.sh [--shape N2,N1] [--install]
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${PROJECT_DIR}/build"

SHAPE="2,4"
INSTALL=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --shape)
            SHAPE="$2"
            shift 2
            ;;
        --install)
            INSTALL=1
            shift
            ;;
        *)
            echo "[WARN] 未知参数: $1"
            shift
            ;;
    esac
done

# ---- 环境检查 ----
if [ -z "$ASCEND_TOOLKIT_HOME" ] && [ -z "$ASCEND_HOME_PATH" ]; then
    echo "[ERROR] 未检测到 CANN 环境变量，请先执行："
    echo "        source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

# ---- 编译 ----
echo "=============================================="
echo "[STEP 1/3] 编译算子"
echo "=============================================="
cd "${PROJECT_DIR}"
bash ./build.sh

# ---- 安装算子包（可选）----
if [ "${INSTALL}" -eq 1 ]; then
    echo "=============================================="
    echo "[STEP 2/3] 安装算子包"
    echo "=============================================="
    CANN_DIR="${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH}}"
    KERNEL_DIR="${CANN_DIR}/opp/kernel/ascend/$(uname -m)/linux-$(uname -m)"
    if [ ! -d "${KERNEL_DIR}" ]; then
        KERNEL_DIR=$(dirname $(find "${CANN_DIR}" -name "libascendcl.so" 2>/dev/null | head -n1)/../kernel/ascend)
    fi
    echo "[INFO] 安装目标: ${KERNEL_DIR}"
    mkdir -p "${KERNEL_DIR}"
    cp "${BUILD_DIR}/AddCustom_op_kernel.so" "${KERNEL_DIR}/"
    echo "[INFO] 安装完成。"
fi

# ---- 仿真验证 ----
echo "=============================================="
echo "[STEP 3/3] pyACL 仿真验证 (shape=${SHAPE})"
echo "=============================================="
python3 "${SCRIPT_DIR}/run_test.py" --shape "${SHAPE}"

echo "=============================================="
echo "[OK] 全部完成。"
echo "=============================================="