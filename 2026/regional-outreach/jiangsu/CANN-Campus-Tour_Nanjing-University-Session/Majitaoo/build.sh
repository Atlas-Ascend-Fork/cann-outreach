#!/bin/bash
# ------------------------------------------------------------------
# AddCustom（add_custom）算子工程编译脚本
# 用法: ./build.sh
# 前置条件:
#   1. 已安装CANN软件包（本工程面向 CANN 8.0.RC2）
#   2. 已加载环境: source <CANN安装路径>/set_env.sh
#      （社区版常见路径: /usr/local/Ascend/ascend-toolkit/set_env.bash）
# 产物: build_out/custom_opp_<os>_<arch>.run 算子安装包
# ------------------------------------------------------------------
set -e

script_path=$(cd "$(dirname "$0")" || exit; pwd)
cd "$script_path"

BUILD_DIR="$script_path/build_out"

# 清理构建输出目录
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

# 获取当前CMake版本
cmake_version=$(cmake --version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -n 1)

if [ "$(printf '%s\n' "3.19.0" "$cmake_version" | sort -V | head -n 1)" = "3.19.0" ]; then
    # cmake >= 3.19: 使用CMakePresets.json中的预设配置
    cmake -S . -B "$BUILD_DIR" --preset=default
else
    # cmake < 3.19: 通过命令行传入构建配置（与CMakePresets.json保持一致）
    cmake -S . -B "$BUILD_DIR" \
        -DCMAKE_BUILD_TYPE=Release \
        -DENABLE_SOURCE_PACKAGE=True \
        -DENABLE_BINARY_PACKAGE=True \
        -DASCEND_COMPUTE_UNIT=ascend910b \
        -Dvendor_name=customize \
        -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann}" \
        -DCMAKE_INSTALL_PREFIX="$BUILD_DIR"
fi

# 编译Kernel与Host侧产物，并打包算子安装包
cmake --build "$BUILD_DIR" --target binary -j"$(nproc)"
cmake --build "$BUILD_DIR" --target package -j"$(nproc)"

echo "=========================================="
echo "构建成功！算子安装包位于 $BUILD_DIR :"
ls -lh "$BUILD_DIR"/custom_opp_*.run 2>/dev/null || ls -lh "$BUILD_DIR"
echo "=========================================="
