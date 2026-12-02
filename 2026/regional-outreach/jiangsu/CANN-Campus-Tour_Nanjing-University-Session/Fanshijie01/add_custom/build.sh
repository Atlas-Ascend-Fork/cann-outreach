#!/bin/bash
# add_custom 算子构建入口
# 用法: ./build.sh [-v <SoC版本>] [-h]
set -e

VERSION="ascend910b3"   # 目标芯片型号，按需修改，如 ascend310b1 / ascend910b3
BUILD_DIR="build_out"

usage() {
    echo "Usage: bash build.sh [-v <SoC version>]"
    echo "  -v  SoC version, e.g. ascend910b3 (default: ascend910b3)"
    echo "  -h  Show this help"
    exit 0
}

while getopts "v:h" opt; do
    case "$opt" in
        v) VERSION="$OPTARG" ;;
        h) usage ;;
        *) usage ;;
    esac
done

# 检查 CANN 环境
if [ -z "$ASCEND_CANN_PACKAGE_RUN_PATH" ]; then
    export ASCEND_CANN_PACKAGE_RUN_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi
source "$ASCEND_CANN_PACKAGE_RUN_PATH/bin/setenv.bash" 2>/dev/null || true

mkdir -p "$BUILD_DIR"

# 1. 编译 Host 侧（内核模式可执行文件的动态库）
cmake -S . -B "$BUILD_DIR" -DSOC_VERSION="$VERSION"
cmake --build "$BUILD_DIR" -j

echo "=========================================="
echo "add_custom build success. Output in $BUILD_DIR"
echo "=========================================="
