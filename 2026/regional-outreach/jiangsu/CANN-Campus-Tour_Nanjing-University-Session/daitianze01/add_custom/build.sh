#!/bin/bash
# ============================================================================
# build.sh — add_custom 自定义算子工程编译入口
#
# 用法（在装有 CANN Toolkit 的 Linux 环境下执行）：
#     ./build.sh                       # 使用环境变量 ASCEND_HOME_PATH 或默认路径
#     ./build.sh /path/to/ascend-toolkit/latest
# ============================================================================
set -e

SHELL_FOLDER=$(cd "$(dirname "$0")" && pwd)
cd "$SHELL_FOLDER"

# ---------------------------------------------------------------------------
# 1. 定位 CANN Toolkit 安装路径
# ---------------------------------------------------------------------------
if [ -n "$1" ]; then
    ASCEND_HOME_PATH="$1"
fi
if [ -z "$ASCEND_HOME_PATH" ]; then
    for p in /usr/local/Ascend/ascend-toolkit/latest \
             /usr/local/Ascend/ascend-toolkit/set_env.sh; do
        if [ -d "$p" ]; then
            ASCEND_HOME_PATH="$p"
            break
        fi
    done
fi
if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "[ERROR] CANN Toolkit not found. Set ASCEND_HOME_PATH or pass the" \
         "path as the first argument, e.g. ./build.sh /usr/local/Ascend/ascend-toolkit/latest"
    exit 1
fi
echo "[INFO] ASCEND_HOME_PATH = $ASCEND_HOME_PATH"

# ---------------------------------------------------------------------------
# 2. CMake 配置与编译
# ---------------------------------------------------------------------------
BUILD_DIR="$SHELL_FOLDER/build"

cmake -S "$SHELL_FOLDER" -B "$BUILD_DIR" \
      -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
      -DCMAKE_BUILD_TYPE=Release

cmake --build "$BUILD_DIR" --target binary package --parallel 8

# ---------------------------------------------------------------------------
# 3. 收尾：清理中间产物，保留算子安装包
# ---------------------------------------------------------------------------
echo "[INFO] Build successfully, output in $BUILD_DIR"
find "$BUILD_DIR" -maxdepth 1 -name 'custom_opp_*.run' -print
