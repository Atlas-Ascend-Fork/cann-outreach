#!/bin/bash
# InplaceRsqrt 算子构建入口
set -e

# 1. 加载 CANN 环境变量（按实际安装路径调整）
if [ -z "${ASCEND_HOME_PATH}" ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

# 2. 编译
mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

echo "[INFO] build done: ./build/inplace_rsqrt"
