#!/bin/bash
# ---------------------------------------------------------------------------
# atanh 算子构建入口
# 用法: bash build.sh [SOC_VERSION]
#   SOC_VERSION: 目标芯片型号，默认 Ascend910B1，可选 Ascend310B1 等
# ---------------------------------------------------------------------------
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
SOC_VERSION="${1:-Ascend910B1}"

# 定位 CANN 工具包
if [ -n "$ASCEND_HOME_PATH" ]; then
    CANN_HOME="$ASCEND_HOME_PATH"
elif [ -d /usr/local/Ascend/ascend-toolkit/latest ]; then
    CANN_HOME=/usr/local/Ascend/ascend-toolkit/latest
elif [ -d /home/HwHiAiUser/Ascend/ascend-toolkit/latest ]; then
    CANN_HOME=/home/HwHiAiUser/Ascend/ascend-toolkit/latest
else
    echo "[ERROR] 未找到 CANN 工具包，请先 setenv 或指定 ASCEND_HOME_PATH"
    exit 1
fi

# 加载 CANN 环境变量（存在时）
if [ -f "$CANN_HOME/bin/setenv.bash" ]; then
    source "$CANN_HOME/bin/setenv.bash"
fi
export ASCEND_HOME_PATH="$CANN_HOME"

echo "[INFO] CANN_HOME = $CANN_HOME"
echo "[INFO] SOC_VERSION = $SOC_VERSION"

# CMake 构建
rm -rf "$SCRIPT_DIR/build"
mkdir -p "$SCRIPT_DIR/build"
cmake -S "$SCRIPT_DIR" -B "$SCRIPT_DIR/build" \
      -DASCEND_HOME_PATH="$CANN_HOME" \
      -DSOC_VERSION="$SOC_VERSION" \
      -DCMAKE_BUILD_TYPE=Release
cmake --build "$SCRIPT_DIR/build" -j8

echo "[INFO] 构建完成，产物位于 $SCRIPT_DIR/build"
