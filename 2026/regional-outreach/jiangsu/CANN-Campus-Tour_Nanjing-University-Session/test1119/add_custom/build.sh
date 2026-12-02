#!/bin/bash
# add_custom 算子一键构建脚本（昇腾 CANN 环境）
#
# 用法：
#   bash build.sh
#
# 产物（build/ 目录下）：
#   add_custom_cpu   —— CPU 调试版，在 x86 上验证算子逻辑
#   add_custom_npu   —— NPU 运行版（Atlas A2 / 昇腾 AI 处理器）

set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${SCRIPT_DIR}"

# 加载 CANN 环境变量（如已手动 source 可忽略失败）
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

mkdir -p build
cd build

cmake .. -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc 2>/dev/null || echo 4)"

echo "----------------------------------------------------------------"
echo "构建完成："
echo "  CPU 调试版: $(pwd)/add_custom_cpu"
echo "  NPU 运行版: $(pwd)/add_custom_npu"
echo "----------------------------------------------------------------"
