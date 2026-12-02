#!/usr/bin/env bash
# ============================================================================
# add_custom 算子构建脚本
#
# 用法（在已安装 CANN 的 Ascend / Linux 机器上）：
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 或你的 CANN 安装路径
#   cd add_custom
#   bash build.sh
#
# ⚠️ 模板：构建入口随 CANN 版本略有差异（CMake / opbuild / ccec 流程），
#    请以本机 CANN 的 AscendC 自定义算子 sample 的 build 流程为准调整。
# ============================================================================
set -e

# 1. 校验 CANN 环境
: "${ASCEND_HOME_INSTALL:?请先 source CANN 的 set_env.sh，例如 source /usr/local/Ascend/ascend-toolkit/set_env.sh}"

# 2. 创建构建目录并执行 CMake + make
mkdir -p build
cd build
cmake .. -DASCEND_HOME="${ASCEND_HOME_INSTALL}"
make -j

echo "构建完成，产物位于 build/ 下。"
