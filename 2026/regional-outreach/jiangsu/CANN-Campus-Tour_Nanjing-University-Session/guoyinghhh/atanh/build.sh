#!/bin/bash
set -e
export ASCEND_TOOLCHAIN=/usr/local/Ascend/ascend-toolkit/latest
rm -rf build
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j
echo "Host侧编译完成"
echo "Kernel侧：使用ascendc编译器编译 op_kernel/relu_kernel.cpp"