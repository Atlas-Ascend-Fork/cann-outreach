#!/bin/bash
# =============================================================================
# add_custom 算子测试 / 验证脚本（编译 + 运行）
#
# 前置条件：
#   1. 已加载 CANN 环境：source /usr/local/Ascend/cann/set_env.sh
#   2. add_custom 算子已完成编译与部署（见工程根目录 build.sh）
#
# 用法：
#   bash scripts/run_test.sh [deviceId]     # deviceId 缺省为 0
#
# 成功标志：输出 "test pass"，退出码 0
# =============================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_OUT="${SCRIPT_DIR}/test_add_custom"

CANN_DIR="${ASCEND_HOME_PATH:-${CANN_PACKAGE_DIR}}"
if [ -z "${CANN_DIR}" ]; then
    echo "[test][ERROR] 未检测到 CANN 环境变量，请先执行："
    echo "    source /usr/local/Ascend/cann/set_env.sh"
    exit 1
fi

# 单算子 API 目录（算子部署后的产出位置）
OPP_DIR="${ASCEND_OPP_PATH:-${CANN_DIR}/opp/vendors/customize/op_api}"
if [ ! -f "${OPP_DIR}/include/aclnn_add_custom.h" ]; then
    echo "[test][ERROR] 未找到 ${OPP_DIR}/include/aclnn_add_custom.h"
    echo "              请先在工程根目录执行 ./build.sh 编译并部署算子。"
    exit 1
fi

# ACL 运行时库名随 CANN 版本不同（新版 libacl_rt.so / 旧版 libascendcl.so），自动探测
CANN_LIB_DIR="${CANN_DIR}/lib64"
ACL_RT_LIB="acl_rt"
if [ ! -f "${CANN_LIB_DIR}/libacl_rt.so" ]; then
    if [ -f "${CANN_LIB_DIR}/common/libacl_rt.so" ]; then
        CANN_LIB_DIR="${CANN_LIB_DIR}/common"
        ACL_RT_LIB="acl_rt"
    elif [ -f "${CANN_LIB_DIR}/libascendcl.so" ]; then
        ACL_RT_LIB="ascendcl"
    else
        echo "[test][ERROR] 未找到 ACL 运行时库（libacl_rt.so / libascendcl.so）。"
        exit 1
    fi
fi

echo "[test] 编译 test_add_custom.cpp ..."
g++ -std=c++17 -o "${BUILD_OUT}" "${SCRIPT_DIR}/test_add_custom.cpp" \
    -I"${CANN_DIR}/include" \
    -I"${OPP_DIR}/include" \
    -L"${CANN_LIB_DIR}" \
    -L"${OPP_DIR}/lib" \
    -l${ACL_RT_LIB} -lacl_op_compiler -lcust_opapi -lpthread \
    -Wl,-rpath,"${CANN_LIB_DIR}" -Wl,-rpath,"${OPP_DIR}/lib"

echo "[test] 运行 test_add_custom（deviceId=${1:-0}）..."
RC=0
"${BUILD_OUT}" "${1:-0}" || RC=$?

if [ ${RC} -eq 0 ]; then
    echo "[test] add_custom 算子验证 PASSED"
else
    echo "[test] add_custom 算子验证 FAILED（退出码 ${RC}）"
fi
exit ${RC}
