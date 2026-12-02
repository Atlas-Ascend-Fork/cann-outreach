#!/bin/bash
# add_custom 算子验证脚本
# 流程: 加载 CANN 环境 -> 安装算子包(如未安装) -> 编译测试程序 -> 运行并比对结果
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_PATH="$(dirname "${SCRIPT_DIR}")"
BUILD_PATH="${BASE_PATH}/build"

echo "========================================"
echo "add_custom 算子验证 (z = x + y, float16, ND, 2D)"
echo "========================================"

# 1. 加载 CANN 环境
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    for ENV_SCRIPT in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/cann/set_env.sh; do
        if [ -f "${ENV_SCRIPT}" ]; then
            source "${ENV_SCRIPT}"
            break
        fi
    done
fi
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    echo "ERROR: ASCEND_HOME_PATH is not set. Please run:"
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi
export ASCEND_HOME_PATH
export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH:-}"
echo "[INFO] ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

VENDOR_DIR="${ASCEND_HOME_PATH}/opp/vendors/add_custom"

# 2. 如未安装算子包，则从构建产物中安装
if [ ! -f "${VENDOR_DIR}/op_api/include/aclnn_add_custom.h" ]; then
    PKG_PATH=$(find "${BUILD_PATH}" -name "*_opp*.run" 2>/dev/null | head -n 1)
    if [ -z "${PKG_PATH}" ] || [ ! -f "${PKG_PATH}" ]; then
        echo "ERROR: 未找到算子安装包，请先执行: bash build.sh"
        exit 1
    fi
    echo "[INFO] 安装算子包: ${PKG_PATH}"
    sh "${PKG_PATH}" --install
    if [ ! -f "${VENDOR_DIR}/op_api/include/aclnn_add_custom.h" ]; then
        echo "ERROR: 算子包安装失败，请尝试手动安装: sh ${PKG_PATH}"
        exit 1
    fi
fi

# 3. 编译测试程序
bash "${SCRIPT_DIR}/build_test.sh"

# 4. 运行验证测试
echo "========================================"
echo "运行 aclnn 验证测试..."
if "${SCRIPT_DIR}/build/test_aclnn_add_custom"; then
    echo "========================================"
    echo "=== PASSED ==="
    echo "========================================"
else
    echo "========================================"
    echo "=== FAILED ==="
    echo "========================================"
    exit 1
fi
