#!/bin/bash
#
# add_custom 算子端到端验证脚本
#
# 前置条件：
#   1. 已加载 CANN 环境变量（source /usr/local/Ascend/cann/set_env.sh）
#   2. 已构建算子工程（bash build.sh）
#   3. 已部署算子包（./build/custom_opp_*.run）
#
# 用法：
#   bash scripts/run_verify.sh [N2 N1]
#   N2 N1 为输入 shape，需满足 N2 * N1 == 16384，默认 8 2048
#
# 程序输出 "test pass" 表示算子验证通过。
#

set -e

CUR_PATH=$(cd "$(dirname "$0")" && pwd)
PROJ_ROOT=$(cd "${CUR_PATH}/.." && pwd)

ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
ASCEND_OPP_PATH=${ASCEND_OPP_PATH:-${ASCEND_HOME_PATH}/opp}

VENDOR_DIR=${ASCEND_OPP_PATH}/vendors/customize
OP_API_INCLUDE=${VENDOR_DIR}/op_api/include
OP_API_LIB=${VENDOR_DIR}/op_api/lib

# 检查算子包是否已部署
if [ ! -f "${OP_API_LIB}/libcust_opapi.so" ]; then
    echo "[verify][ERROR] 未找到算子包: ${OP_API_LIB}/libcust_opapi.so"
    echo "[verify] 请先执行 bash build.sh，再执行 ./build/custom_opp_*.run 部署算子包。"
    exit 1
fi

# 设置单算子 API 库路径
export LD_LIBRARY_PATH=${OP_API_LIB}:${LD_LIBRARY_PATH}

# 编译验证程序
BUILD_DIR=${CUR_PATH}/build
mkdir -p "${BUILD_DIR}"

g++ -std=c++17 \
    -I${ASCEND_HOME_PATH}/include \
    -I${OP_API_INCLUDE} \
    "${CUR_PATH}/verify.cpp" \
    -L${ASCEND_HOME_PATH}/lib64 \
    -L${OP_API_LIB} \
    -lcust_opapi -lnnopbase -lacl_rt \
    -Wl,-rpath,${OP_API_LIB} -Wl,-rpath,${ASCEND_HOME_PATH}/lib64 \
    -o "${BUILD_DIR}/execute_add_op"

# 运行验证程序（参数透传：N2 N1）
"${BUILD_DIR}/execute_add_op" "$@"
