#!/bin/bash
# kernel 单文件编译脚本（由 CMakeLists.txt 调用）
# 用法: bash build_kernel.sh <SOC_VERSION> <ASCEND_HOME_PATH> <SRC> <DST>
set -e

SOC=$1
CANN=$2
SRC=$3
DST=$4

ccec_bin="$CANN/bin/ccec"
[ -x "$ccec_bin" ] || ccec_bin="$CANN/latest/bin/ccec"

"$ccec_bin" "$SRC" \
    --save-temps \
    --aicore-type "$SOC" \
    --common-compile-options \
    -I"$CANN/include" \
    -o "$DST"
