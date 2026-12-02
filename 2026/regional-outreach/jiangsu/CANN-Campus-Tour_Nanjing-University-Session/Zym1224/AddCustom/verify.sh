#!/usr/bin/env bash
#===============================================================================
# AddCustom 算子端到端验证脚本
#
# 前置条件(按顺序):
#   1. 已加载 CANN 环境变量: source <CANN安装路径>/set_env.sh
#   2. 已编译并部署算子包:
#        cd ../AddCustom && ./build.sh binary && ./build.sh deploy
#      (二进制发布模式可直接通过 aclnn 单算子 API 调用)
#
# 用法:
#   ./verify.sh                 # 编译验证工程并运行, 校验 z = x + y
#   ./verify.sh rebuild         # 先清理再编译运行
#
# 验证成功标志: 程序输出 "test pass", 脚本退出码为 0
#===============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
CANN_INSTALL_PREFIX="${CANN_INSTALL_PREFIX:-/usr/local/Ascend/cann}"
PARALLEL_JOBS="$(nproc 2>/dev/null || echo 8)"

log()  { echo -e "\033[32m[verify.sh]\033[0m $*"; }
warn() { echo -e "\033[33m[verify.sh] WARNING:\033[0m $*"; }
die()  { echo -e "\033[31m[verify.sh] ERROR:\033[0m $*" >&2; exit 1; }

# ----------------------------- 环境检查 --------------------------------------
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
        log "自动加载 CANN 环境变量: /usr/local/Ascend/ascend-toolkit/set_env.sh"
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
    elif [ -f "/usr/local/Ascend/cann/set_env.sh" ]; then
        log "自动加载 CANN 环境变量: /usr/local/Ascend/cann/set_env.sh"
        source /usr/local/Ascend/cann/set_env.sh
    else
        die "未检测到 CANN 环境变量, 请先执行: source <CANN安装路径>/set_env.sh"
    fi
fi
log "CANN 环境: ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

# 确认算子包已部署(单算子 API 头文件存在)
OP_API_INC="${ASCEND_OPP_PATH:-${CANN_INSTALL_PREFIX}/opp}/vendors/customize/op_api/include"
if [ ! -f "${OP_API_INC}/aclnn_add_custom.h" ]; then
    die "未找到 ${OP_API_INC}/aclnn_add_custom.h, 请先编译部署算子包: cd ../AddCustom && ./build.sh binary && ./build.sh deploy"
fi
log "算子 API 已就绪: ${OP_API_INC}/aclnn_add_custom.h"

# ----------------------------- 编译验证工程 ----------------------------------
if [ "${1:-}" = "rebuild" ]; then
    log "清理构建产物: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
fi

log "编译验证工程 (CANN 路径: ${CANN_INSTALL_PREFIX})"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCANN_INSTALL_PREFIX="${CANN_INSTALL_PREFIX}" \
    -DCMAKE_SKIP_RPATH=TRUE
cmake --build "${BUILD_DIR}" --parallel "${PARALLEL_JOBS}"

EXEC_BIN="${SCRIPT_DIR}/output/execute_add_op"
[ -x "${EXEC_BIN}" ] || die "未生成可执行文件: ${EXEC_BIN}"

# ----------------------------- 运行验证 --------------------------------------
# 设置单算子 API 动态库路径
export LD_LIBRARY_PATH="${ASCEND_OPP_PATH:-${CANN_INSTALL_PREFIX}/opp}/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH:-}"

log "运行验证程序: ${EXEC_BIN}"
RUN_OUTPUT="$("${EXEC_BIN}" 2>&1)"
RUN_STATUS=$?
echo "${RUN_OUTPUT}"

if [ ${RUN_STATUS} -ne 0 ]; then
    die "验证程序运行失败 (exit=${RUN_STATUS}), 请检查上方输出"
fi

if echo "${RUN_OUTPUT}" | grep -q "test pass"; then
    log "验证通过: test pass (z = x + y 逐元素校验成功)"
else
    die "未检测到 'test pass' 输出, 验证失败"
fi
