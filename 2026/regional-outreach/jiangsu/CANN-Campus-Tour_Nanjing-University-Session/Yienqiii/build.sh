#!/bin/bash
# Gcd123 算子工程编译入口脚本
# 用法: sh build.sh [soc_version]   例如: sh build.sh ascend910b
set -e
SOC_VERSION=${1:-ascend910b}
mkdir -p build_out
cd build_out
cmake -DASCEND_SOC_SERIES=${SOC_VERSION} -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)
