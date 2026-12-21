#!/usr/bin/env bash
# add_custom 算子工程构建入口
#
# 用法：
#   ./build.sh              # 编译 Host 侧动态库（libadd_custom_host.so）
#   ./build.sh kernel     # 额外编译 Kernel 侧目标文件（add_custom.o）
#   ./build.sh clean      # 清理 build/ 目录后退出
#
# 依赖：
#   1. 已安装 CANN 工具套件，并执行过环境脚本，例如：
#        source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   2. 系统已安装 cmake（>=3.16）与 g++
#
# 产物：
#   build/lib/libadd_custom_host.so   Host 侧动态库（tiling + shape 推导）
#   build/kernel/add_custom.o        Kernel 侧目标文件（build.sh kernel 时生成）

set -eu

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

if [ "${1:-}" = "clean" ]; then
    rm -rf "${BUILD_DIR}"
    echo "clean done: ${BUILD_DIR} removed"
    exit 0
fi

if [ -z "${ASCEND_TOOLKIT_HOME:-}" ]; then
    echo "ERROR: ASCEND_TOOLKIT_HOME is not set." >&2
    echo "Please source the CANN toolkit environment first, e.g.:" >&2
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh" >&2
    exit 1
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake "${SCRIPT_DIR}" -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc)" add_custom_host

if [ "${1:-}" = "kernel" ]; then
    make -j"$(nproc)" add_custom_kernel
fi

echo "build done: ${BUILD_DIR}/lib/libadd_custom_host.so"