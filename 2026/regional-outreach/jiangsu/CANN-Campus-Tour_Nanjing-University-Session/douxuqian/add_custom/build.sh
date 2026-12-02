#!/bin/bash
# add_custom 自定义算子编译脚本 (Linux + CANN 8.x + NPU 环境)
set -e
cd "$(dirname "$0")"

# ---- 1. 加载 CANN 环境 (按实际安装路径修改) ----
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# ---- 2. 编译 host 侧 (op_host -> build/op_host/AddCustom.so) ----
rm -rf build
cmake -S . -B build
cmake --build build -j8

# ---- 3. 编译 kernel 并打包算子包 ----
# 不同 CANN 版本 op-build 参数略有差异, 可先执行 op-build -h 确认;
# 若需要显式指定目录, 追加 --op_proto ./op_proto --op_kernel ./op_kernel
${ASCEND_HOME}/tools/ops/ops-build/bin/op-build \
    --pkg_path ./output \
    --op_type AddCustom \
    --pkg_so ./build/op_host/AddCustom.so

echo "算子包输出目录: ./output"
ls -l output/
