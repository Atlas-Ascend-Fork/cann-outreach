#!/bin/bash
# add_custom 算子包部署脚本
#
# 用法：
#   bash scripts/deploy.sh                      # 自动查找 build/*_opp_*.run 并部署
#   bash scripts/deploy.sh build/xxx.run        # 或显式指定 .run 安装包
#
# 前提：已完成编译（bash build.sh）

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(dirname "${SCRIPT_DIR}")

if [ -n "${1:-}" ]; then
    RUN_FILE="$1"
else
    RUN_FILE=$(ls -1 "${PROJECT_DIR}"/build/*_opp_*.run 2>/dev/null | head -n 1 || true)
fi

if [ -z "${RUN_FILE:-}" ] || [ ! -f "${RUN_FILE}" ]; then
    echo "错误: 未找到 .run 算子安装包，请先执行 bash build.sh" >&2
    exit 1
fi

echo "==> 部署算子包: ${RUN_FILE}"
bash "${RUN_FILE}"

VENDOR_DIR="${ASCEND_OPP_PATH:-/usr/local/Ascend/cann/opp}/vendors/customize"
if [ ! -d "${VENDOR_DIR}" ]; then
    echo "警告: 未找到 ${VENDOR_DIR}，请检查上方部署输出" >&2
    exit 1
fi

echo "==> 部署成功，算子包位于: ${VENDOR_DIR}"
echo "==> 请设置单算子 API 库路径（当前终端）:"
echo "    export LD_LIBRARY_PATH=${VENDOR_DIR}/op_api/lib/:\$LD_LIBRARY_PATH"
