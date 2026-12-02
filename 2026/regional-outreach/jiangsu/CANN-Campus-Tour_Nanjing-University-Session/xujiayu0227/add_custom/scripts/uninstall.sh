#!/bin/bash
# uninstall.sh —— 卸载已部署的自定义算子包
# 用法: bash scripts/uninstall.sh

set -e

# 卸载路径与 install.sh 的部署路径保持一致：优先取环境变量，其次默认 CANN 路径
ASCEND_HOME="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}"

VENDOR_DIR="${ASCEND_HOME}/opp/vendors/custom"
if [ ! -d "${VENDOR_DIR}" ]; then
    echo "[ERROR] 未在 ${VENDOR_DIR} 找到已部署的自定义算子，无需卸载。"
    exit 1
fi

rm -rf "${VENDOR_DIR}"
echo "[INFO] 已卸载自定义算子：${VENDOR_DIR}"
