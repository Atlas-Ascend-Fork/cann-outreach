#!/bin/bash
# AddCustom (add_custom) 算子功能验证脚本
#
# 用法:
#   1. source $ASCEND_HOME_PATH/set_env.sh
#   2. ./build.sh（先完成算子构建安装）
#   3. ./scripts/run_validate.sh
#
# 脚本会编译 scripts/validate_add_custom.cc 并执行，
# 验证 shape=[8, 64]、float16、ND 格式下 z = x + y 的逐元素数值正确性。
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ -z "${ASCEND_HOME_PATH:-}" ] || [ ! -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    echo "[ERROR] 请先设置 CANN 环境: source \$ASCEND_HOME_PATH/set_env.sh" >&2
    exit 1
fi

OPS_DIR="${ASCEND_HOME_PATH}/custom_install/ascendc/ops"
KERNEL_SO="${OPS_DIR}/kernel_ops/kernels/libadd_custom.so"
HOST_SO="${OPS_DIR}/host_ops/opskernel/libadd_custom_host.so"

if [ ! -f "${KERNEL_SO}" ] || [ ! -f "${HOST_SO}" ]; then
    echo "[ERROR] 未找到算子库，请先在项目根目录执行 ./build.sh 构建安装。" >&2
    echo "  期望文件:" >&2
    echo "    ${KERNEL_SO}" >&2
    echo "    ${HOST_SO}" >&2
    exit 1
fi

# 自定义算子查找路径
export ASCEND_CUSTOM_OPP_PATH="${OPS_DIR}"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

g++ -std=c++17 -O2 \
    -I"${ASCEND_HOME_PATH}/include" \
    -I"${ASCEND_HOME_PATH}/ascendc/include" \
    -L"${ASCEND_HOME_PATH}/lib64" \
    -L"${ASCEND_HOME_PATH}/ascendc/lib64" \
    -Wl,-rpath,${ASCEND_HOME_PATH}/lib64 \
    -Wl,-rpath,${ASCEND_HOME_PATH}/ascendc/lib64 \
    "${SCRIPT_DIR}/validate_add_custom.cc" \
    -lacl_rt -lopapi \
    -o "${WORK_DIR}/validate_add_custom"

"${WORK_DIR}/validate_add_custom"
