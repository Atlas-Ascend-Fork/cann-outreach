#!/bin/bash
# add_custom —— 算子工程编译 + 安装入口脚本
#
# 前置条件：已安装 CANN（默认路径 /usr/local/Ascend/cann，可用 ASCEND_HOME_PATH 指定）
# 用法   ：./build.sh [target]    # target 默认 package
#
# 产物   ：
#   build_out/custom_opp_<os>_<arch>.run   算子安装包（构建后自动安装）
#   build_out/autogen/                     自动生成的单算子 API 头文件与动态库
#                                          （aclnn_add_custom.h / libcust_opapi.so）

set -e

# ---- 1. 加载 / 检查 CANN 环境 ----
if [ ! $ASCEND_HOME_PATH ]; then
    ASCEND_HOME_PATH=/usr/local/Ascend/cann
    source $ASCEND_HOME_PATH/bin/setenv.bash
fi
export ASCEND_TENSOR_COMPILER_INCLUDE=$ASCEND_HOME_PATH/compiler/include
export LD_PRELOAD=${ASCEND_HOME_PATH}/x86_64-linux/lib64/libmmpa.so

if [ -z "$BASE_LIBS_PATH" ]; then
  if [ -z "$ASCEND_HOME_PATH" ]; then
    if [ -z "$ASCEND_AICPU_PATH" ]; then
      echo "please set env."
      exit 1
    else
      export ASCEND_HOME_PATH=$ASCEND_AICPU_PATH
    fi
  else
    export ASCEND_HOME_PATH=$ASCEND_HOME_PATH
  fi
else
  export ASCEND_HOME_PATH=$BASE_LIBS_PATH
fi
echo "using ASCEND_HOME_PATH: $ASCEND_HOME_PATH"

# ---- 2. 配置并编译（编译变量直接内嵌，无 CMakePresets.json 依赖）----
BUILD_DIR="build_out"
mkdir -p $BUILD_DIR
rm -rf $BUILD_DIR/*

target=package
if [ "$1"x != ""x ]; then target=$1; fi

cmake -S . -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_SOURCE_PACKAGE=True \
    -DENABLE_BINARY_PACKAGE=True \
    -DASCEND_COMPUTE_UNIT=kirinx90 \
    -DENABLE_TEST=True \
    -Dvendor_name=customize \
    -DASCEND_CANN_PACKAGE_PATH=$ASCEND_HOME_PATH \
    -DASCEND_PYTHON_EXECUTABLE=python3 \
    -DCMAKE_INSTALL_PREFIX=$PWD/$BUILD_DIR \
    -DENABLE_CROSS_COMPILE=False \
    -DCMAKE_CROSS_PLATFORM_COMPILER=/usr/bin/aarch64-linux-gnu-g++
cmake --build "$BUILD_DIR" --target binary -j$(nproc)
cmake --build "$BUILD_DIR" --target $target -j$(nproc)

if [ $? -ne 0 ]; then
    echo "ERROR: build custom op run package failed!"
    exit 1
fi

# ---- 3. 安装算子包 ----
cd $BUILD_DIR
OS_ID=$(cat /etc/os-release | grep "^ID=" | awk -F= '{print $2}')
OS_ID=$(echo $OS_ID | sed -e 's/^"//' -e 's/"$//')
arch=$(uname -m)
./custom_opp_${OS_ID}_${arch}.run --quiet
if [ $? -ne 0 ]; then
    echo "ERROR: install custom op run package failed!"
    exit 1
fi
echo "INFO: install custom op run package success!"
