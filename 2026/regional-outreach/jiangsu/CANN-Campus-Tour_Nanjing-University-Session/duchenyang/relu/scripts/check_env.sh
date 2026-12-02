#!/bin/bash
##############################################################################
# Relu 算子开发/验证环境检查脚本
#
# 用法:
#   bash scripts/check_env.sh
#
# 依次检查: CANN 环境变量、构建工具链、NPU 设备、Python 验证环境
##############################################################################

PASS=0
WARN=0

check() {
    if [ "$1" -eq 0 ]; then
        echo "[OK]   $2"
        PASS=$((PASS + 1))
    else
        echo "[WARN] $2"
        WARN=$((WARN + 1))
    fi
}

echo "===== CANN 环境 ====="
if [ -n "${ASCEND_HOME_PATH}" ] && [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    check 0 "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
else
    check 1 "未设置 ASCEND_HOME_PATH（请先 source <CANN安装路径>/set_env.sh）"
fi
if [ -n "${ASCEND_OPP_PATH}" ]; then
    check 0 "ASCEND_OPP_PATH=${ASCEND_OPP_PATH}"
else
    check 1 "未设置 ASCEND_OPP_PATH（source set_env.sh 后自动生成）"
fi

echo "===== 构建工具链 ====="
if command -v cmake >/dev/null 2>&1; then
    check 0 "cmake $(cmake --version | head -n1 | awk '{print $3}')"
else
    check 1 "未找到 cmake（要求 >= 3.19）"
fi
if command -v gcc >/dev/null 2>&1; then
    check 0 "gcc $(gcc --version | head -n1 | awk '{print $4}')"
else
    check 1 "未找到 gcc"
fi

echo "===== NPU 设备 ====="
if command -v npu-smi >/dev/null 2>&1; then
    if npu-smi info >/dev/null 2>&1; then
        check 0 "NPU 设备可访问（npu-smi info 正常）"
    else
        check 1 "npu-smi info 执行失败（驱动/固件未就绪或无 NPU 设备）"
    fi
else
    check 1 "未找到 npu-smi（驱动未安装或 ASCEND_HOME_PATH 未设置）"
fi

echo "===== Python 验证环境 ====="
if command -v python3 >/dev/null 2>&1; then
    check 0 "python3 $(python3 --version 2>&1 | awk '{print $2}')"
    python3 -c "import numpy" 2>/dev/null && check 0 "numpy 已安装" || check 1 "numpy 未安装（pip install numpy）"
    python3 -c "import torch, torch_npu" 2>/dev/null && check 0 "torch + torch_npu 已安装" || check 1 "torch 或 torch_npu 未安装（test_relu.py 无法运行）"
else
    check 1 "未找到 python3"
fi

echo ""
echo "检查完成: ${PASS} OK, ${WARN} WARN"
[ "${WARN}" -eq 0 ]
