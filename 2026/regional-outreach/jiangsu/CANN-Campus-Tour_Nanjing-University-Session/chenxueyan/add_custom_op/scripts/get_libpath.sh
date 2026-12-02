#!/bin/bash
# =========================================================
# 辅助脚本：定位 CANN toolkit 安装目录
# 结果写入全局变量 ASCEND_HOME_PATH
# 用法：. scripts/get_libpath.sh
# 查找顺序：
#   1. $ASCEND_HOME/ascend-toolkit/latest
#   2. $ASCEND_TOOLKIT_HOME
#   3. /usr/local/Ascend/ascend-toolkit/latest
# =========================================================

if [ -n "$ASCEND_HOME" ] && [ -d "$ASCEND_HOME/ascend-toolkit/latest" ]; then
    ASCEND_HOME_PATH="$ASCEND_HOME/ascend-toolkit/latest"
elif [ -n "$ASCEND_TOOLKIT_HOME" ] && [ -d "$ASCEND_TOOLKIT_HOME" ]; then
    ASCEND_HOME_PATH="$ASCEND_TOOLKIT_HOME"
elif [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
    ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
else
    echo "[ERROR] 未找到 CANN toolkit，请设置环境变量 ASCEND_HOME 或 ASCEND_TOOLKIT_HOME"
    exit 1
fi
