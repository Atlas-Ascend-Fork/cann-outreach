#!/usr/bin/env bash
# add_custom 算子编译脚本（Linux + CANN toolkit）
# 用法: ./build.sh [ascend910b|ascend310p]
set -euo pipefail

cd "$(dirname "$0")"

# ---- 1. 加载 CANN 环境变量 ----
# shellcheck disable=SC1091
source scripts/init_env.sh

# 目标平台: ascend910b（910 系列）/ ascend310p（310 系列）
PLATFORM="${1:-ascend910b}"

mkdir -p build

# ---- 2. 编译 kernel（device 侧）----
ccec -c op_kernel/add_custom.cpp \
    -o build/add_custom.o \
    -D__DAV_C__ \
    -DCONFIG_PLATFORM=${PLATFORM} \
    -I"${ASCEND_HOME_PATH}/include" \
    -I"${ASCEND_HOME_PATH}/ascendc/include" \
    -I"${ASCEND_HOME_PATH}/kernelsrc/common" \
    -Iop_host

# ---- 3. 链接为动态库 ----
ccec -shared build/add_custom.o -o build/libadd_custom.so

echo "编译完成: build/libadd_custom.so (platform=${PLATFORM})"
