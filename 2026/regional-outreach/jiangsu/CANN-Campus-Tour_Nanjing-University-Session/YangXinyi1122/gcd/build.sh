#!/usr/bin/env bash
# gcd123 算子构建脚本（Linux + CANN 环境）
#
# 前置条件：
#   1. 已安装 CANN toolkit，并执行过：source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   2. 纯逻辑测试无需 CANN，任何环境可直接执行下方“仅逻辑测试”部分
set -e

TOP_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${TOP_DIR}/build"

# ---------- 仅编译并运行纯 C++ 逻辑测试（无 CANN 依赖） ----------
echo ">>> 编译并运行逻辑测试 (无 CANN 依赖) ..."
g++ -std=c++11 -O2 -o "${TOP_DIR}/gcd123_logic_test" "${TOP_DIR}/test/gcd123_logic_test.cpp"
"${TOP_DIR}/gcd123_logic_test"

# ---------- 完整算子构建（需要 CANN 环境） ----------
# 推荐方式：使用 msOpGen 生成工程骨架后，将本工程 op_kernel / op_host / test 拷贝进去构建，
# 参考：https://www.hiascend.com/document  《CANN 算子开发指南 - 自定义算子开发》
#
# 参考方式（本仓库 CMake 为参考实现，参数需按 CANN 版本调整）：
if [ -n "${ASCEND_HOME}" ] || [ -d /usr/local/Ascend/ascend-toolkit ]; then
    echo ">>> 检测到 CANN 环境，开始完整构建 ..."
    mkdir -p "${BUILD_DIR}" && cd "${BUILD_DIR}"
    cmake ..
    make -j"$(nproc)"
    ctest --output-on-failure
else
    echo ">>> 未检测到 CANN 环境，跳过完整构建（仅逻辑测试已通过）"
    echo ">>> 安装 CANN 并 source set_env.sh 后重新执行本脚本"
fi
