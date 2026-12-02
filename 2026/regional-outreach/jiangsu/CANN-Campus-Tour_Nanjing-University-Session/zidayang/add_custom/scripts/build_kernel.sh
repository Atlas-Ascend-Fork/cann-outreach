#!/usr/bin/env bash
# 使用 ccec 编译 Ascend C kernel
# 用法：build_kernel.sh [ASCEND_HOME] [DEVICE_NAME]
set -e
cd "$(dirname "$0")/.."

ASCEND_HOME="${1:-${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}"
DEVICE_NAME="${2:-${DEVICE_NAME:-ascend910b}}"

# ccec 路径随 CANN 版本略有差异，如找不到请按实际安装位置调整
CCEC="$ASCEND_HOME/tools/ccec_compiler/ccec"
if [ ! -x "$CCEC" ]; then
    echo "未找到 ccec: $CCEC" >&2
    echo "请检查 ASCEND_HOME 设置及 CANN 版本对应的 ccec 路径" >&2
    exit 1
fi

mkdir -p build/kernel
"$CCEC" -c op_kernel/add_custom.asc \
    -o build/kernel/add_custom.o \
    --device_name="$DEVICE_NAME" \
    -I op_kernel \
    -I op_host

echo "kernel 构建完成: build/kernel/add_custom.o"
