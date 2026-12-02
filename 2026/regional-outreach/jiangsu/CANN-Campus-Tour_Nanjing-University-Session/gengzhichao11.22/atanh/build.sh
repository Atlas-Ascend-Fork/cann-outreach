#!/bin/bash
# 编译脚本示例（需先 source CANN 环境变量）
set -e

export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}

mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j8

echo "=== 编译完成 ==="
echo "host so: build/libatanh_custom_host.so"
echo "kernel 请使用 CANN 的 kernel 编译命令（或 MindStudio）编译 op_kernel/atanh_custom.cpp"
