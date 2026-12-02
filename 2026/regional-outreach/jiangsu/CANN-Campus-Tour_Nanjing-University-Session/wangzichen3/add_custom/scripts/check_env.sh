#!/bin/bash
# =============================================================================
# CANN 环境与硬件检查脚本
#
# 用法：
#   bash scripts/check_env.sh
#
# 检查内容：
#   1. CANN 软件包是否已安装；
#   2. cmake 版本（需要 3.16 及以上）；
#   3. Ascend 设备信息（npu-smi info，仅在有硬件时输出）。
# =============================================================================

ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann}

echo "=========================================="
echo "1. 检查 CANN 软件包"
echo "=========================================="
if [ -d "${ASCEND_CANN_PACKAGE_PATH}" ]; then
    echo "[OK] 找到 CANN 软件包: ${ASCEND_CANN_PACKAGE_PATH}"
    if [ -f "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh" ] || [ -f "${ASCEND_CANN_PACKAGE_PATH}/set_env.bash" ]; then
        echo "[OK] 找到环境变量脚本 (set_env.sh / set_env.bash)"
    else
        echo "[WARN] 未找到 set_env.sh / set_env.bash，请确认 CANN 安装完整"
    fi
else
    echo "[FAIL] 未找到 CANN 软件包目录: ${ASCEND_CANN_PACKAGE_PATH}"
    echo "       请先安装 CANN，或通过 ASCEND_CANN_PACKAGE_PATH 环境变量指定安装路径"
    exit 1
fi

echo ""
echo "=========================================="
echo "2. 检查 CMake（需要 3.16 及以上）"
echo "=========================================="
if command -v cmake >/dev/null 2>&1; then
    echo "[OK] $(cmake --version | head -n 1)"
else
    echo "[FAIL] 未找到 cmake，请先安装 cmake 3.16 及以上版本"
    exit 1
fi

echo ""
echo "=========================================="
echo "3. 检查 Ascend 设备 (npu-smi info)"
echo "=========================================="
if [ -f "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh"
elif [ -f "${ASCEND_CANN_PACKAGE_PATH}/set_env.bash" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_CANN_PACKAGE_PATH}/set_env.bash"
fi
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info || echo "[WARN] npu-smi info 执行失败，请确认驱动与固件已正确安装"
else
    echo "[WARN] 未找到 npu-smi，本机可能没有 Ascend 硬件（不影响算子工程编译）"
fi

echo ""
echo "=========================================="
echo "环境检查完成"
echo "=========================================="
