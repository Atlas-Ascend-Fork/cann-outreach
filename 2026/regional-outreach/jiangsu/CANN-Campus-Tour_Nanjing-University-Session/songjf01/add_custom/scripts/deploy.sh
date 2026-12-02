#!/bin/bash
# =============================================================================
# add_custom 算子包部署脚本
#
# 将编译产物 build/custom_opp_*.run (由 ./build.sh 生成) 安装到
# CANN 目录下 $ASCEND_OPP_PATH/vendors/customize/。
#
# 用法:
#   bash scripts/deploy.sh
#
# 前置:
#   1. 已加载 CANN 环境变量 (source /usr/local/Ascend/cann/set_env.sh，
#      加载后具备 ASCEND_OPP_PATH 环境变量)；
#   2. 已执行 ./build.sh 生成算子包。
# =============================================================================
set -e

# 回到工程根目录
cd "$(dirname "$0")/.."

RUN_PKG="$(ls build/custom_opp_*.run 2>/dev/null | head -n 1 || true)"
if [ -z "${RUN_PKG}" ]; then
    echo "[deploy] 错误: 未找到 build/custom_opp_*.run，请先执行 ./build.sh" >&2
    exit 1
fi

if [ -z "${ASCEND_OPP_PATH}" ]; then
    echo "[deploy] 错误: 环境变量 ASCEND_OPP_PATH 未设置。" >&2
    echo "[deploy] 请先加载 CANN 环境，例如: source /usr/local/Ascend/cann/set_env.sh" >&2
    exit 1
fi

echo "[deploy] 安装算子包: ${RUN_PKG}"
sh "${RUN_PKG}"

if [ -d "${ASCEND_OPP_PATH}/vendors/customize/op_api" ]; then
    echo "[deploy] 部署完成: ${ASCEND_OPP_PATH}/vendors/customize/"
    echo "[deploy] 调用算子前请设置单算子 API 库路径:"
    echo "[deploy]   export LD_LIBRARY_PATH=${ASCEND_OPP_PATH}/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}"
else
    echo "[deploy] 警告: 未找到 ${ASCEND_OPP_PATH}/vendors/customize/op_api，请检查上方安装日志。" >&2
    exit 1
fi
