#!/bin/bash
# =============================================================================
# build.sh —— gcd123 算子构建入口
# 用法:
#   bash build.sh [build_dir]
#   默认 build_dir 为当前目录下的 build/
#
# 依赖:
#   - 已安装并 source 过 CANN Ascend-toolkit 环境（ASCEND_HOME_PATH 指向其安装目录）
#   - cmake >= 3.16
#   - make
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${1:-$SCRIPT_DIR/build}"

# 若未显式设置，尝试从常见安装路径探测 Ascend toolkit
if [ -z "$ASCEND_HOME_PATH" ]; then
    if [ -n "$ASCEND_TOOLKIT_HOME" ]; then
        ASCEND_HOME_PATH="$ASCEND_TOOLKIT_HOME"
    elif [ -d /usr/local/Ascend/ascend-toolkit/latest ]; then
        ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    else
        echo "错误: 未找到 ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME，"
        echo "请先 source Ascend-toolkit 的环境脚本，例如:"
        echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
        exit 1
    fi
fi
export ASCEND_HOME_PATH

CANN_PATH="$ASCEND_HOME_PATH"
if [ ! -f "$CANN_PATH/include/akkernel_kernel.h" ]; then
    echo "警告: 在 $CANN_PATH/include/ 下未找到 akkernel_kernel.h，"
    echo "请确认 ASCEND_HOME_PATH 指向 Ascend-toolkit 安装目录。"
fi

echo "=============================================="
echo "构建算子: gcd123"
echo "ASCEND_HOME_PATH: $ASCEND_HOME_PATH"
echo "build 目录: $BUILD_DIR"
echo "=============================================="

mkdir -p "$BUILD_DIR"

cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" \
      -DCANN_PATH="$CANN_PATH" \
      -DCMAKE_BUILD_TYPE=Release

cmake --build "$BUILD_DIR" --target gcd123_kernel gcd123_host -j"$(nproc 2>/dev/null || echo 4)"

echo "构建完成，产物位于: $BUILD_DIR"
ls -lh "$BUILD_DIR"/*.so 2>/dev/null || true
