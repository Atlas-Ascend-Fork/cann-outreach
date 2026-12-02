#!/bin/bash
# add_custom 自定义算子包卸载脚本
#
# 用法：bash scripts/uninstall.sh
#
# 警告：本脚本删除 $ASCEND_OPP_PATH/vendors/customize 整个目录。
#      若同一 vendors/customize 下部署过多个自定义算子包，会一并删除，
#      如有需要请先备份。

set -e

VENDOR_DIR="${ASCEND_OPP_PATH:-/usr/local/Ascend/cann/opp}/vendors/customize"

if [ ! -d "${VENDOR_DIR}" ]; then
    echo "未部署算子包（${VENDOR_DIR} 不存在），无需卸载"
    exit 0
fi

echo "==> 即将删除: ${VENDOR_DIR}"
read -r -p "确认删除? [y/N] " ans
if [ "${ans}" != "y" ] && [ "${ans}" != "Y" ]; then
    echo "已取消"
    exit 0
fi

rm -rf "${VENDOR_DIR}"
echo "==> 删除完成"
