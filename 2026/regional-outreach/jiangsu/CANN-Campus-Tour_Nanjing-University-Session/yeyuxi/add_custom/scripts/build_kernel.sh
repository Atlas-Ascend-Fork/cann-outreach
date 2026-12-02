#!/bin/bash
# 辅助脚本：调用 CANN 自带 ccec 编译器编译 Kernel 侧代码
# 用法: bash build_kernel.sh <CANN路径> <输出目录> <kernel源文件...>
set -e

CANN_PATH="$1"
OUT_DIR="$2"
shift 2
SRC_FILES="$@"

if [ -z "$CANN_PATH" ] || [ -z "$SRC_FILES" ]; then
    echo "Usage: bash build_kernel.sh <CANN_PATH> <OUT_DIR> <kernel sources...>"
    exit 1
fi

# 算子适配的芯片型号，可按实际环境修改（如 Ascend910B1、Ascend310B1 等）
SOC_VERSION=${SOC_VERSION:-Ascend910B1}

CCEC="$CANN_PATH/compiler/ccec_compiler/bin/ccec"
if [ ! -x "$CCEC" ]; then
    echo "ccec not found at: $CCEC"
    exit 1
fi

mkdir -p "$OUT_DIR"

for SRC in $SRC_FILES; do
    OBJ="$OUT_DIR/$(basename "${SRC%.cpp}").o"
    echo "Compiling kernel: $SRC -> $OBJ"
    "$CCEC" \
        --kernel-name=add_custom \
        --target="$SOC_VERSION" \
        -O3 \
        -I"$(dirname "$SRC")" \
        -I"$(dirname "$SRC")/../op_host" \
        -o "$OBJ" \
        "$SRC"
done

echo "Kernel build done."
