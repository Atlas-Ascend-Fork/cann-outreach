#!/usr/bin/env bash
# ============================================================================
# add_custom 算子编译脚本
#
# 用法：
#   ./build.sh                 # 默认 board：ascend910b
#   ./build.sh ascend910       # 指定 board
#
# 依赖：已安装 CANN 工具包（Linux），且 CANN_PATH 或 ASCEND_HOME_PATH 之一已设置
# 产物：build/op_kernel/add_custom.o
# ============================================================================
set -e

BOARD_NAME="${1:-ascend910b}"

# ---------- 定位 CANN 工具包 ----------
CANN_PATH="${CANN_PATH:-${ASCEND_HOME_PATH}}"
if [ -z "$CANN_PATH" ]; then
    for p in /usr/local/Ascend/ascend-toolkit/latest \
             "$HOME/ascend/toolkit/latest"; do
        if [ -d "$p/tools/npu-compiler" ]; then
            CANN_PATH="$p"
            break
        fi
    done
fi
if [ -z "$CANN_PATH" ] || [ ! -d "$CANN_PATH/tools/npu-compiler" ]; then
    echo "错误：未找到 CANN 工具包（npu-compiler），请设置 CANN_PATH 或 ASCEND_HOME_PATH"
    exit 1
fi

NPU_COMPILER="$CANN_PATH/tools/npu-compiler"
BUILD_DIR="build"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR/op_kernel"

echo ">>> 编译 add_custom.o（board：$BOARD_NAME）"
"$NPU_COMPILER/ascendc/bin/ascendc" \
    -I"$CANN_PATH/include" \
    -I"$CANN_PATH/tools/asc-devkit/asc" \
    -I"op_kernel" \
    -c "op_kernel/add_custom.cpp" \
    -o "$BUILD_DIR/op_kernel/add_custom.o" \
    --board-name="$BOARD_NAME"

echo ">>> 编译完成：$BUILD_DIR/op_kernel/add_custom.o"
