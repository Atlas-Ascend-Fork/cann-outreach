#!/bin/bash
# =============================================================================
# uninstall.sh
# 自定义算子包卸载脚本
#
# 功能：卸载已部署到 CANN 算子库中的 add_custom 自定义算子包
#       （删除 $ASCEND_OPP_PATH/vendors/<vendor_name> 目录）。
#
# 用法：
#   bash scripts/uninstall.sh                 # 默认卸载 $ASCEND_OPP_PATH/vendors/customize
#   bash scripts/uninstall.sh <install_path>  # 指定算子库安装目录，
#                                             # 如 bash scripts/uninstall.sh /usr/local/Ascend/cann/opp
# =============================================================================

set -e

VENDOR_NAME="customize"

# 算子库目录：优先使用用户指定路径，其次环境变量，最后默认路径
if [ -n "${1}" ]; then
    OPP_PATH="${1}"
elif [ -n "${ASCEND_OPP_PATH}" ]; then
    OPP_PATH="${ASCEND_OPP_PATH}"
else
    OPP_PATH="/usr/local/Ascend/cann/opp"
fi

VENDOR_DIR="${OPP_PATH}/vendors/${VENDOR_NAME}"

if [ ! -d "${VENDOR_DIR}" ]; then
    echo "自定义算子包 ${VENDOR_NAME} 未安装（目录 ${VENDOR_DIR} 不存在），无需卸载。"
    exit 0
fi

echo "开始卸载自定义算子包：${VENDOR_DIR}"
rm -rf "${VENDOR_DIR}"

# 若 ASCEND_CUSTOM_OPP_PATH 中包含该算子包路径，提醒用户清理环境变量
if [ -n "${ASCEND_CUSTOM_OPP_PATH:-}" ] && [[ ":${ASCEND_CUSTOM_OPP_PATH}:" == *":${VENDOR_DIR}:"* ]]; then
    echo "提示：当前 ASCEND_CUSTOM_OPP_PATH 仍包含 ${VENDOR_DIR}，"
    echo "      请手动从该环境变量中移除该路径，并重新 source 环境后生效。"
fi

echo "自定义算子包卸载完成。"
