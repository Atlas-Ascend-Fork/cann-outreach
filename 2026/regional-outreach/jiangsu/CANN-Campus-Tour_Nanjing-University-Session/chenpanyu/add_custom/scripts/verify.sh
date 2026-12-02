#!/bin/bash
# ============================================================================
# add_custom 算子辅助验证脚本
#
# 功能：
#   1. 检查 CANN 环境是否已配置（ASCEND_HOME_PATH / ccec / python）；
#   2. 检查 build/ 目录下算子构建产物是否齐全；
#   3. 给出算子安装与后续验证步骤提示。
#
# 用法：
#   bash scripts/verify.sh
#
# 说明：
#   本脚本只做检查与提示，不执行编译、不运行算子。
# ============================================================================
set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
BUILD_DIR="${PROJECT_DIR}/build"

PASS_COUNT=0
FAIL_COUNT=0

check() {
    local desc="$1"
    local ok="$2"
    if [ "${ok}" -eq 0 ]; then
        echo "[ OK ] ${desc}"
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        echo "[FAIL] ${desc}"
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

echo "============================================================"
echo " add_custom 算子环境 / 产物检查"
echo "============================================================"

# ---------------------------------------------------------------------------
# 1. CANN 环境检查
# ---------------------------------------------------------------------------
echo ""
echo "--- CANN 环境 ---"
if [ -n "${ASCEND_HOME_PATH:-}" ]; then
    check "ASCEND_HOME_PATH 已设置: ${ASCEND_HOME_PATH}" 0
else
    check "ASCEND_HOME_PATH 已设置" 1
    echo "       请先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
fi

if command -v ccec >/dev/null 2>&1 || [ -x "${ASCEND_HOME_PATH:-/nonexistent}/tools/ccec" ]; then
    check "Ascend C 编译工具 ccec 可用" 0
else
    check "Ascend C 编译工具 ccec 可用" 1
fi

if command -v python3 >/dev/null 2>&1; then
    check "python3 可用: $(python3 --version 2>&1)" 0
else
    check "python3 可用" 1
fi

if python3 -c "import numpy" >/dev/null 2>&1; then
    check "python3 依赖 numpy 已安装" 0
else
    check "python3 依赖 numpy 已安装" 1
fi

# ---------------------------------------------------------------------------
# 2. 构建产物检查
# ---------------------------------------------------------------------------
echo ""
echo "--- 构建产物 ---"
if [ -f "${BUILD_DIR}/op_host/libadd_custom_ophost.so" ]; then
    check "Host 库存在: ${BUILD_DIR}/op_host/libadd_custom_ophost.so" 0
else
    check "Host 库存在: ${BUILD_DIR}/op_host/libadd_custom_ophost.so" 1
    echo "       请先执行: ./build.sh"
fi

if [ -f "${BUILD_DIR}/op_kernel/libadd_custom_kernel.so" ]; then
    check "Kernel 库存在: ${BUILD_DIR}/op_kernel/libadd_custom_kernel.so" 0
else
    check "Kernel 库存在: ${BUILD_DIR}/op_kernel/libadd_custom_kernel.so" 1
    echo "       请先执行: ./build.sh"
fi

if [ -f "${BUILD_DIR}/op_kernel/add_custom_kernel.o" ]; then
    check "设备对象文件存在: ${BUILD_DIR}/op_kernel/add_custom_kernel.o" 0
else
    check "设备对象文件存在: ${BUILD_DIR}/op_kernel/add_custom_kernel.o" 1
fi

# ---------------------------------------------------------------------------
# 3. 后续步骤提示
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo " 检查结果: OK=${PASS_COUNT}  FAIL=${FAIL_COUNT}"
if [ "${FAIL_COUNT}" -eq 0 ]; then
    echo " 环境就绪。后续步骤："
    echo "   1. 将产物安装到 CANN 算子库路径（见 README.md“算子安装”一节）"
    echo "   2. 执行验证: python3 ${SCRIPT_DIR}/test_add_custom.py"
else
    echo " 存在未通过项，请按上方提示处理后重试。"
fi
echo "============================================================"

[ "${FAIL_COUNT}" -eq 0 ]
