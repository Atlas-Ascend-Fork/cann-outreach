#!/bin/bash
# ==============================================================================
# AddCustom 算子编译脚本
# 用法：bash build.sh [NPU架构版本]    （默认 dav-2201，对应 Atlas A2/910B）
# 依赖：CANN Toolkit 8.1+（bisheng 编译器、g++、cmake）
# ==============================================================================
set -e

NPU_ARCH=${1:-dav-2201}

# 加载 CANN 环境变量（bisheng 等）
if [ -f "$HOME/Ascend/ascend-toolkit/set_env.sh" ]; then
    source "$HOME/Ascend/ascend-toolkit/set_env.sh"
fi

echo "[INFO] NPU 架构版本：${NPU_ARCH}"

# CMake 编译（Host 侧 .so + Kernel 侧 .o）
mkdir -p build
cd build
cmake .. -DNPU_ARCH=${NPU_ARCH}
make -j8

echo "[INFO] 编译完成："
echo "  - Host 侧算子库：build/libadd_custom.so"
echo "  - Kernel 侧目标：build/add_custom_kernel.o"
