#!/bin/bash
# add_custom 算子工程编译入口脚本
# 用法: ./build.sh  (在工程根目录执行，需已 source CANN 环境变量 set_env.bash)

set -e

# 1. 清理并创建编译目录
rm -rf build_out
mkdir -p build_out

# 2. CMake 配置（读取 CMakePresets.json 中的编译配置）
cmake -S . -B build_out --preset=default

# 3. 编译（生成 Host 侧库与 Kernel 二进制）
cmake --build build_out --target binary -j$(nproc)

# 4. 打包（生成自定义算子 .run 安装包）
cmake --build build_out --target package -j$(nproc)

echo "=============================="
echo "编译成功！安装包已生成在 build_out/ 目录"
echo "安装示例: ./build_out/custom_opp_<os>_<arch>.run --install-path=<path>"
echo "=============================="
