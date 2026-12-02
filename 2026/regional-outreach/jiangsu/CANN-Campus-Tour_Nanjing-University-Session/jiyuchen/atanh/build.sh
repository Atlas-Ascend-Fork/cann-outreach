#!/bin/bash
# build.sh : 编译 atanh 自定义算子工程
# 用法: bash build.sh <SOC_VERSION>   如 Ascend910B1 / Ascend310B1 / Ascend910A
set -e

SOC=${1:-Ascend910B1}

# 1. 加载 CANN 环境变量
if [ -z "$ASCEND_HOME_PATH" ]; then
    if [ -d /usr/local/Ascend/ascend-toolkit/latest ]; then
        source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
    elif [ -d ~/Ascend/ascend-toolkit/latest ]; then
        source ~/Ascend/ascend-toolkit/latest/set_env.sh
    else
        echo "错误: 未找到 CANN toolkit, 请先 source set_env.sh"; exit 1
    fi
fi

# 2. 生成测试数据
python3 scripts/gen_data.py

# 3. CMake 编译 (op_host 动态库 + op_kernel 设备算子)
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
      -DSOC_VERSION="$SOC"
cmake --build build -j
cmake --install build --prefix out

echo "==> 编译完成: out/atanh_host.so (算子定义), out/atanh.o (设备算子)"
echo "==> 运行与校验请参考 README.md"
