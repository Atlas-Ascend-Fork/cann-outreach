#!/bin/bash
# add_custom 算子构建入口脚本。
# 用法: bash build.sh [SOC_VERSION]
#   SOC_VERSION 可选，缺省 ascend910b，可传 ascend310b / ascend910 等。
set -e

CUR_DIR=$(cd "$(dirname "$0")" && pwd)
export ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
SOC_VERSION=${1:-ascend910b}

if [ ! -d "$ASCEND_CANN_PACKAGE_PATH" ]; then
    echo "[ERROR] 未找到 CANN 包: $ASCEND_CANN_PACKAGE_PATH"
    echo "请先安装 CANN Toolkit，并通过 export ASCEND_CANN_PACKAGE_PATH=... 指定路径。"
    exit 1
fi

# 加载环境变量（如 ascend-atlas 场景由 ~/.bashrc 自动加载，此处显式 source 一次）
if [ -f "$ASCEND_CANN_PACKAGE_PATH/bin/setenv.bash" ]; then
    source "$ASCEND_CANN_PACKAGE_PATH/bin/setenv.bash"
fi

BUILD_DIR="$CUR_DIR/build_out"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

echo "[INFO] CANN 包路径: $ASCEND_CANN_PACKAGE_PATH"
echo "[INFO] SoC 版本:    $SOC_VERSION"

cd "$BUILD_DIR"
cmake .. -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION="$SOC_VERSION"
make -j"$(nproc)"

echo "[INFO] 构建完成，产物位于: $BUILD_DIR"
echo "       - Host 侧算子库:  $BUILD_DIR/libadd_custom.so"
echo "       - Kernel 侧算子库: $BUILD_DIR/libadd_custom_kernel.so"
