#!/bin/bash
# ============================================================
# Relu 算子一键编译脚本
# 用法: ./build.sh
# 说明: 自动加载 CANN 环境 -> cmake 配置 -> 编译
# ============================================================
set -e

# 1. 定位 CANN 工具包(默认 /usr/local/Ascend/ascend-toolkit/latest,
#    如安装路径不同,请修改此处或先手动 source <CANN路径>/set_env.sh)
CANN_TOOLKIT=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}

# 加载 CANN 环境变量
if [ -f "${CANN_TOOLKIT%/latest}/set_env.sh" ]; then
    source "${CANN_TOOLKIT%/latest}/set_env.sh"
fi

# 2. cmake 配置(Release 编译真实算子;改成 Debug 则切到 sim 仿真模式)
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH="${CANN_TOOLKIT}"

# 3. 编译
cmake --build build -j

echo ""
echo "编译完成! 产物位于:"
echo "  build/packages/vendors/customize/op_api/lib/libascendc_customize_kernel_lib.so"
echo "  build/packages/vendors/customize/op_api/lib/libascendc_customize_host_lib.so"
