#!/bin/bash
#
# AddCustom 算子验证脚本
# 用法: bash scripts/run_test.sh
#
# 验证方式: 编译并运行 scripts/test_add_custom.cpp，通过 aclnn 单算子 API
#           调用 add_custom 算子，并与 Host 侧参考结果逐元素比对。
#
# 前置条件:
#   1. 已加载 CANN 环境变量: source /usr/local/Ascend/cann/set_env.sh
#   2. 已完成算子包安装: ./build.sh -p
#   3. 可先执行 bash scripts/check_env.sh 检查环境
#
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# CANN 安装路径（可用环境变量 CANN_INSTALL_PREFIX 覆盖）
CANN_PREFIX="${CANN_INSTALL_PREFIX:-/usr/local/Ascend/cann}"
# 自定义算子包部署路径
ASCEND_OPP_PATH="${ASCEND_OPP_PATH:-${CANN_PREFIX}/opp}"
OP_API_PATH="${ASCEND_OPP_PATH}/vendors/customize/op_api"

# 前置检查
if [ -z "${ASCEND_HOME_PATH}" ] && [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "[错误] 未检测到 CANN 环境变量，请先执行: source ${CANN_PREFIX}/set_env.sh"
    exit 1
fi
if [ ! -f "${OP_API_PATH}/lib/libcust_opapi.so" ]; then
    echo "[错误] 未找到单算子 API 库: ${OP_API_PATH}/lib/libcust_opapi.so"
    echo "       请先在工程根目录执行: ./build.sh -p"
    exit 1
fi

BUILD_DIR="${PROJECT_ROOT}/build_out"
mkdir -p "${BUILD_DIR}"
TEST_BIN="${BUILD_DIR}/test_add_custom"

echo "[1/3] 编译验证程序: scripts/test_add_custom.cpp -> ${TEST_BIN}"
g++ -std=c++17 -o "${TEST_BIN}" "${SCRIPT_DIR}/test_add_custom.cpp" \
    -I"${CANN_PREFIX}/include" \
    -I"${OP_API_PATH}/include" \
    -L"${CANN_PREFIX}/lib64" \
    -L"${OP_API_PATH}/lib" \
    -lcust_opapi -lnnopbase -lacl_rt \
    -Wl,-rpath,"${CANN_PREFIX}/lib64" \
    -Wl,-rpath,"${OP_API_PATH}/lib"

echo "[2/3] 运行验证程序..."
set +e
"${TEST_BIN}"
ret=$?
set -e

echo "[3/3] 验证结果: $([ ${ret} -eq 0 ] && echo 'test pass（通过）' || echo "test failed（失败，ret=${ret}）")"
exit ${ret}
