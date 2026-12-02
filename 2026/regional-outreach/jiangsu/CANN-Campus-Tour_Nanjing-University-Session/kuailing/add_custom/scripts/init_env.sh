#!/usr/bin/env bash
# 昇腾 CANN 环境变量初始化
# 用法: source scripts/init_env.sh
#       （可先 export ASCEND_HOME_PATH=<toolkit路径> 指定安装位置）

if [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi
export ASCEND_HOME_PATH

if [ ! -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    echo "错误: 未找到 ${ASCEND_HOME_PATH}/set_env.sh，请检查 CANN 安装位置或设置 ASCEND_HOME_PATH" >&2
    return 1 2>/dev/null || exit 1
fi

# shellcheck disable=SC1091
source "${ASCEND_HOME_PATH}/set_env.sh"

echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
echo "CANN 环境变量已加载"
