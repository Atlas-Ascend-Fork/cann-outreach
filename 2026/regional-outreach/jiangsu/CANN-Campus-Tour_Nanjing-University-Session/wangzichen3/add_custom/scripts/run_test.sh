#!/bin/bash
# =============================================================================
# add_custom 算子验证入口脚本
#
# 前置条件：
#   1. 算子包已编译并安装：
#        bash build.sh
#        source /usr/local/Ascend/cann/set_env.sh
#        ./build_out/custom_opp_*.run
#   2. 本机存在可用的 Ascend 设备（npu-smi info 可见）；
#   3. python3 与 numpy 可用。
#
# 用法：
#   bash scripts/run_test.sh                          # 使用默认 shape 验证
#   bash scripts/run_test.sh --shapes 4x32 16x512     # 指定 shape（2D，N2xN1）
#
# 算子包安装目录定位顺序：
#   1. 环境变量 ADD_CUSTOM_OPP_PATH（显式指定，优先级最高）；
#   2. 环境变量 ASCEND_CUSTOM_OPP_PATH（指定目录安装场景，set_env.bash 设置）；
#   3. $ASCEND_OPP_PATH/vendors/customize（默认安装路径）。
# =============================================================================
set -e

SCRIPT_PATH=$(cd "$(dirname "$0")" && pwd)

# -----------------------------------------------------------------------------
# 1. source CANN 环境变量
# -----------------------------------------------------------------------------
ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann}
if [ -f "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh"
elif [ -f "${ASCEND_CANN_PACKAGE_PATH}/set_env.bash" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_CANN_PACKAGE_PATH}/set_env.bash"
else
    echo "[ERROR] 未找到 CANN 环境变量脚本: ${ASCEND_CANN_PACKAGE_PATH}/set_env.sh"
    echo "        请先安装 CANN，或通过 ASCEND_CANN_PACKAGE_PATH 指定安装路径"
    exit 1
fi

# -----------------------------------------------------------------------------
# 2. 定位已安装的算子包，并将 aclnn 调用库加入动态链接搜索路径
# -----------------------------------------------------------------------------
OPP_PATH=${ADD_CUSTOM_OPP_PATH:-${ASCEND_OPP_PATH:-/usr/local/Ascend/cann/opp}/vendors/customize}
if [ ! -f "${OPP_PATH}/op_api/lib/libcust_opapi.so" ]; then
    echo "[ERROR] 未找到算子包: ${OPP_PATH}/op_api/lib/libcust_opapi.so"
    echo "        请先执行 build.sh 编译，并安装 build_out 目录下的 custom_opp_*.run 包，"
    echo "        或通过 ADD_CUSTOM_OPP_PATH 环境变量指定算子包安装目录"
    exit 1
fi
export LD_LIBRARY_PATH="${OPP_PATH}/op_api/lib:${LD_LIBRARY_PATH:-}"
echo "[INFO] 使用算子包: ${OPP_PATH}"

# -----------------------------------------------------------------------------
# 3. 执行验证脚本（aclnn 单算子 API 调用并与 CPU 参考结果比对）
# -----------------------------------------------------------------------------
python3 "${SCRIPT_PATH}/test_add_custom.py" "$@"
