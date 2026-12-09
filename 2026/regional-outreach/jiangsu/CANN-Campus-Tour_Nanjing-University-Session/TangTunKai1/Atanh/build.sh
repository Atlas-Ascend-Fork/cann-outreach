#!/bin/bash
# atanh 自定义算子一键构建脚本（需在安装了 CANN 的 Linux 环境执行）
# 用法: ./build.sh [目标芯片, 默认 ascend910b]
set -e

SOC_SERIES=${1:-ascend910b}

# 探测 CANN 环境
if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
    else
        echo "[ERROR] 未检测到 CANN 环境，请先执行 source <Ascend toolkit 安装路径>/set_env.sh 或设置 ASCEND_HOME_PATH 环境变量"
        exit 1
    fi
fi

echo "[INFO] 构建目标芯片: ${SOC_SERIES}"
rm -rf build
cmake -S . -B build -DASCEND_SOC_SERIES=${SOC_SERIES}
cmake --build build --target binary package --parallel 8

echo "[INFO] 构建完成，算子安装包（custom_opp_*.run）位于 build 目录"
