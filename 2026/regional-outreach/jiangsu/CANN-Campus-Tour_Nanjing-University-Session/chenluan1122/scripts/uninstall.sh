#!/bin/bash
#
# uninstall.sh - 卸载 AddCustom 自定义算子包
#
# 移除安装到 $ASCEND_OPP_PATH/vendors/customize/ 下的算子文件。
#

CUSTOMIZE_DIR="${ASCEND_OPP_PATH}/vendors/customize"

if [ -z "${ASCEND_OPP_PATH}" ]; then
    echo "错误: ASCEND_OPP_PATH 未设置，请先 source CANN 环境:"
    echo "  source /usr/local/Ascend/cann/set_env.sh"
    exit 1
fi

if [ ! -d "${CUSTOMIZE_DIR}" ]; then
    echo "算子未安装（目录不存在）: ${CUSTOMIZE_DIR}"
    exit 0
fi

echo "正在卸载算子: ${CUSTOMIZE_DIR}"
rm -rf "${CUSTOMIZE_DIR}"
echo "卸载完成。"
