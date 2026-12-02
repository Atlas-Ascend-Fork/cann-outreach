#!/bin/bash
# =============================================================================
# add_custom 算子包 —— 卸载脚本
#
# 功能：从 CANN 的 vendors 目录移除已部署的 add_custom 算子包（customize vendor）。
#
# 用法：
#   ./scripts/uninstall.sh
#
# 注意：该脚本会删除 ${ASCEND_OPP_PATH}/vendors/customize 整个 vendor 目录。
#       若同目录下还部署了其他自定义算子，请谨慎执行。
# =============================================================================

set -e

VENDOR_DIR="${ASCEND_OPP_PATH:-/usr/local/Ascend/cann/opp}/vendors/customize"

if [ ! -d "${VENDOR_DIR}" ]; then
    echo "[uninstall.sh] 未检测到已部署的算子: ${VENDOR_DIR}，无需卸载。"
    exit 0
fi

echo "[uninstall.sh] 即将删除: ${VENDOR_DIR}"
read -r -p "确认删除该 vendor 目录？(输入 yes 继续) " confirm
if [ "${confirm}" != "yes" ]; then
    echo "[uninstall.sh] 已取消。"
    exit 0
fi

rm -rf "${VENDOR_DIR}"
echo "[uninstall.sh] 卸载完成。"
