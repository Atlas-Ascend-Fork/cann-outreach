#!/bin/bash
set -eo pipefail

# 激活cann环境，可根据实际情况修改，在线环境一般不用修改，
if [ -z "${ASCEND_TOOLKIT_HOME:-}" ]; then
    echo "[ERROR] ASCEND_TOOLKIT_HOME 未设置。请先安装/解压 CANN toolkit 并 export ASCEND_TOOLKIT_HOME=<toolkit 安装路径> 后重试。" >&2
    exit 1
fi

source "$ASCEND_TOOLKIT_HOME/set_env.sh"
mkdir -p build
export ASC_DIR="$ASCEND_HOME_PATH/aarch64-linux/tikcpp/ascendc_kernel_cmake/"
cd build/ && \
cmake .. && \
make && \
./div_bf16_test
