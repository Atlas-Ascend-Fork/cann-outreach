#!/bin/bash
# build.sh — 一键编译脚本
# 用法: bash build.sh [SOC_VERSION]  默认 ascend910b
set -e

SOC_VERSION=${1:-ascend910b}
ARCH=$(uname -m)
ASCEND_HOME=${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit/latest}

source ${ASCEND_HOME}/bin/setenv.bash 2>/dev/null || source ${ASCEND_HOME}/set_env.sh

echo ">>> [1/3] 编译 Kernel 侧 (add_custom.cpp)"
ccec --kernel_name=add_custom \
     --platform=${SOC_VERSION} \
     -O2 -mllvm -cce-aicore-function-support=1 \
     -I${ASCEND_HOME}/include -I. \
     -c add_custom.cpp -o add_custom.o

echo ">>> [2/3] 编译 Host 侧 (main.cpp)"
g++ -std=c++17 -O2 \
    -I${ASCEND_HOME}/include -I. \
    -L${ASCEND_HOME}/lib64 \
    main.cpp add_custom.o \
    -lascendcl -ltiling_api -lc_sec \
    -o add_custom_host

echo ">>> [3/3] 编译完成，输出: ./add_custom_host"
echo "运行前请生成数据: python3 data_generator.py"
