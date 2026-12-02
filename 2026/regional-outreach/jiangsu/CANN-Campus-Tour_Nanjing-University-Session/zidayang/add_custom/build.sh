#!/usr/bin/env bash
# add_custom 构建入口
#
# 用法：
#   export ASCEND_HOME=/usr/local/Ascend/ascend-toolkit/latest
#   ./build.sh
# 可选环境变量：
#   DEVICE_NAME  目标芯片型号，默认 ascend910b
#                例：DEVICE_NAME=ascend310b3 ./build.sh
set -e
cd "$(dirname "$0")"

ASCEND_HOME="${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
DEVICE_NAME="${DEVICE_NAME:-ascend910b}"

echo "==> [1/2] 构建 host 侧 tiling 库 (CMake)"
cmake -S . -B build/host -DCMAKE_BUILD_TYPE=Release
cmake --build build/host -j"$(nproc 2>/dev/null || echo 4)"

echo "==> [2/2] 构建算子 kernel (ccec)"
bash scripts/build_kernel.sh "$ASCEND_HOME" "$DEVICE_NAME"

echo ""
echo "构建完成，产物："
echo "  host   : build/host/lib/libadd_custom_tiling.so"
echo "  kernel : build/kernel/add_custom.o"
