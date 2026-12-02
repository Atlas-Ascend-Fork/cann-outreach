#!/bin/bash
# ============================================================
# add_custom 算子包卸载脚本
#
# 用法:
#   ./uninstall.sh
#
# 作用: 删除部署目录 $ASCEND_OPP_PATH/vendors/customize/
#       即 custom_opp 算子包安装产生的全部内容
# ============================================================

OPP_ROOT=${ASCEND_OPP_PATH:-/usr/local/Ascend/cann/opp}
VENDOR_DIR="${OPP_ROOT}/vendors/customize"

if [ -d "${VENDOR_DIR}" ]; then
    rm -rf "${VENDOR_DIR}"
    echo "已删除: ${VENDOR_DIR}"
else
    echo "目录不存在，无需卸载: ${VENDOR_DIR}"
fi
