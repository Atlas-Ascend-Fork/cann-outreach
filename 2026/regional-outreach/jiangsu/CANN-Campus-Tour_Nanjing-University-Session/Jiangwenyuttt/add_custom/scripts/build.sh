#!/usr/bin/env bash
# AddCustom 自定义算子构建脚本（需要 CANN 环境：Linux + Ascend NPU）
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    export ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi

mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc)"
cp ../op_host/op_proto.json .
echo "构建完成: build/libkernel.so / libtiling.so / op_proto.json"
