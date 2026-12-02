#!/bin/bash
#
# scripts/build_kernel.sh — 编译 inplace_rsqrt 原位算子 kernel（ccec）
#
# 用法：
#   bash scripts/build_kernel.sh                 # 默认 Ascend910B1
#   DEVICE=Ascend310P3 bash scripts/build_kernel.sh
#
set -e

# ---------- 0. 环境检查 ----------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
    if [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
        source "${ASCEND_HOME_PATH}/set_env.sh"
        echo "已加载环境变量: ${ASCEND_HOME_PATH}/set_env.sh"
    else
        echo "错误: 未找到 ${ASCEND_HOME_PATH}/set_env.sh" >&2
        echo "请先执行: source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh" >&2
        exit 1
    fi
fi

# 目标芯片：默认 910B，310B 请通过环境变量 DEVICE=Ascend310P3 覆盖
DEVICE=${DEVICE:-Ascend910B1}

SCRIPT_DIR=$(cd "$(dirname "$0")/.." && pwd)   # 算子根目录
BUILD_DIR=${SCRIPT_DIR}/build
mkdir -p "${BUILD_DIR}"

# ---------- 1. 编译 kernel 为 .o ----------
ccec -c "${SCRIPT_DIR}/op_kernel/inplace_rsqrt_op_kernel.c" \
    -o "${BUILD_DIR}/inplace_rsqrt_op_kernel.o" \
    --ccec-device=${DEVICE} \
    --ccec-kernel \
    --ccec-verbose

echo ""
echo "编译成功: ${BUILD_DIR}/inplace_rsqrt_op_kernel.o"
echo "目标芯片: ${DEVICE}"
