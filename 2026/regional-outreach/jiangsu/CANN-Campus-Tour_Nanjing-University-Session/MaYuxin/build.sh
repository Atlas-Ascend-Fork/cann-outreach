#!/bin/bash
# add_custom 算子编译脚本
# 用法：
#   ./build.sh                          # 使用默认参数（ascend910b / customize）
#   ./build.sh -s ascend910b -v myvendor  # 指定 AI 处理器系列与厂商标识
set -e

SOC="ascend910b"
VENDOR="customize"

while getopts "s:v:" opt; do
    case ${opt} in
        s) SOC="${OPTARG}" ;;
        v) VENDOR="${OPTARG}" ;;
        *) echo "用法: $0 [-s <soc>] [-v <vendor>]"; exit 1 ;;
    esac
done

echo "==================== 编译 add_custom 算子 ===================="
echo "ASCEND_SOC_SERIES : ${SOC}"
echo "vendor_name       : ${VENDOR}"
echo "==============================================================="

# 1. 配置
cmake -S . -B build \
    -DASCEND_SOC_SERIES="${SOC}" \
    -Dvendor_name="${VENDOR}" \
    -DCMAKE_BUILD_TYPE=Release

# 2. 编译并打包（binary 编译算子二进制，package 生成算子安装包）
cmake --build build --target binary package --parallel 8

echo "编译完成，算子安装包位于 build/ 目录（形如 custom_opp_*.run）"
