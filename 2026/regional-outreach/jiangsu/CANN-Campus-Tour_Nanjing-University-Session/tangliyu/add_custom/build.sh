#!/bin/bash
# =============================================================================
# InplaceRsqrt 算子构建脚本（Kernel Launch 方式）
#
# 用法:
#   ./build.sh                         # 默认 ascend910b1
#   ./build.sh ascend910b2             # 指定芯片架构
#
# 前置: 已 source CANN 环境脚本 set_env.sh / ascend_toolkit_env.sh
# =============================================================================
set -e

# ---- 环境 -------------------------------------------------------------------
if [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
    elif [ -f ~/Ascend/ascend-toolkit/set_env.sh ]; then
        source ~/Ascend/ascend-toolkit/set_env.sh
    else
        echo "[build] ERROR: ASCEND_TOOLKIT_HOME 未设置，请先 source CANN 环境脚本"
        exit 1
    fi
fi

ARCH="${1:-ascend910b1}"
BUILD_DIR="$(dirname "$0")/build"
HOST_BIN_DIR="${BUILD_DIR}/bin"
KERNEL_OBJ_DIR="${BUILD_DIR}/kernel"
EXE_NAME=inplace_rsqrt

mkdir -p "${HOST_BIN_DIR}" "${KERNEL_OBJ_DIR}" "$(dirname "$0")/output"

# ---- 1. 编译 Kernel 侧（ccec，生成设备侧目标文件） ----------------------------
echo "[build] compiling kernel (${ARCH}) ..."
ccec -c -O3 -std=c++17 \
    --cce-aicore-arch=${ARCH} \
    -I"$(dirname "$0")/op_host" \
    -I"${ASCEND_TOOLKIT_HOME}/include" \
    -o "${KERNEL_OBJ_DIR}/${EXE_NAME}.o" \
    "$(dirname "$0")/op_kernel/inplace_rsqrt.cpp"

# ---- 2. 编译 Host 侧并链接 Kernel 目标文件 -----------------------------------
echo "[build] compiling host and linking ..."
g++ -O3 -std=c++17 \
    -I"$(dirname "$0")/op_host" \
    -I"${ASCEND_TOOLKIT_HOME}/include" \
    -I"${ASCEND_TOOLKIT_HOME}/include/acl" \
    -o "${HOST_BIN_DIR}/${EXE_NAME}" \
    "$(dirname "$0")/op_host/inplace_rsqrt.cpp" \
    "$(dirname "$0")/op_host/main.cpp" \
    "${KERNEL_OBJ_DIR}/${EXE_NAME}.o" \
    -L"${ASCEND_TOOLKIT_HOME}/lib64" \
    -lascendcl -ltilingapi \
    -Wl,-rpath,"${ASCEND_TOOLKIT_HOME}/lib64"

echo "[build] done: ${HOST_BIN_DIR}/${EXE_NAME}"
echo "[build] 运行验证请执行:"
echo "  python3 scripts/gen_data.py 8 4 2 128 ."
echo "  ${HOST_BIN_DIR}/${EXE_NAME} input/input_x.bin output/output_z.bin"
echo "  python3 scripts/verify_result.py ."
