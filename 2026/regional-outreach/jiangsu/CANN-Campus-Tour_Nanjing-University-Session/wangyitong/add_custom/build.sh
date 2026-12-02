#!/bin/bash
# =============================================================================
# add_custom 算子工程编译入口脚本(参考实现)
#
# 标准流程中, 工程骨架(含 build.sh / CMakePresets.json / cmake/ / framework/
# / scripts/)由 `msopgen gen` 按 CANN 版本自动生成。本文件展示标准编译三步:
#   1) CMake 配置   2) 编译   3) 打包
# 若你已通过 msopgen 生成了工程, 请优先使用其自动生成的 build.sh。
# =============================================================================
set -e

ROOT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${ROOT_DIR}"

# 0) 前置: 设置 CANN 环境变量(路径按实际安装位置修改)
# source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 1) 清理并创建构建目录
rm -rf build build_out
mkdir -p build
cd build

# 2) CMake 配置
#    读取工程根目录 CMakePresets.json(由 msopgen 生成), 其中需先设置
#    ASCEND_CANN_PACKAGE_PATH 为本机 CANN 安装路径, 如 /usr/local/Ascend/latest
cmake --preset default

# 3) 编译
make -j"$(nproc)"

# 4) 打包(由 msopgen 生成的 scripts/ 完成), 产出:
#    build_out/custom_opp_<os>_<arch>.run
echo "================ build success ================"
echo "自定义算子安装包: ${ROOT_DIR}/build_out/custom_opp_*.run"
