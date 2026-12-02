#!/bin/bash
# add_custom 算子构建入口脚本
# 用法: ./build.sh
# 说明: 需先 source CANN 环境变量（set_env.sh），本脚本调用 cmake 完成算子二进制与算子包构建。

set -e

# 构建目录
BUILD_DIR="build_out"

# 配置阶段：从 CMakeLists.txt 生成构建文件
cmake -S . -B "${BUILD_DIR}"

# 构建阶段：编译算子二进制并打包生成 .run 算子安装包
cmake --build "${BUILD_DIR}" --target binary package --parallel 8

echo "构建完成。算子安装包输出在 ${BUILD_DIR} 目录下（custom_opp_*.run）。"
