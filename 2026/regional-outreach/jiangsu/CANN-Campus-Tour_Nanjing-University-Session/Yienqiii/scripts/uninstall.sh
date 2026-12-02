#!/bin/bash
# Gcd123 算子卸载脚本
# 功能: 删除已安装到 CANN 算子库的 customize 算子包
# 用法: sh scripts/uninstall.sh
# 注意: 会删除整个 customize 目录（其中可能包含其他自定义算子），执行前请先确认
set -e

if [ -n "$ASCEND_OPP_PATH" ]; then
    INSTALL_PATH="${ASCEND_OPP_PATH}/vendors/customize"
elif [ -n "$ASCEND_HOME_PATH" ]; then
    INSTALL_PATH="${ASCEND_HOME_PATH}/opp/vendors/customize"
else
    INSTALL_PATH="/usr/local/Ascend/latest/opp/vendors/customize"
fi

if [ ! -d "$INSTALL_PATH" ]; then
    echo "未找到已安装的算子包: $INSTALL_PATH"
    exit 0
fi

echo "即将删除: $INSTALL_PATH"
read -p "确认删除? (yes/no) " CONFIRM
if [ "$CONFIRM" != "yes" ]; then
    echo "已取消"
    exit 0
fi

rm -rf "$INSTALL_PATH"
echo "卸载完成"
