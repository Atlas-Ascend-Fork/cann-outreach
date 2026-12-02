#!/bin/bash
# atanh 算子编译脚本
# 用法: bash build.sh          （默认使用环境变量中的 CANN 路径）
#       bash build.sh ascend910b4
set -e

# 1. CANN 包路径
export ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
if [ ! -d "$ASCEND_CANN_PACKAGE_PATH" ]; then
    echo "错误: 未找到 CANN 包路径 $ASCEND_CANN_PACKAGE_PATH"
    echo "请先 export ASCEND_CANN_PACKAGE_PATH=<你的CANN安装路径>"
    exit 1
fi
source $ASCEND_CANN_PACKAGE_PATH/bin/setenv.bash 2>/dev/null || \
    source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 编译
mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j8
cd ..

echo "=============================================="
echo "编译完成，产物："
echo "  build/libatanh_kernel.so   (设备侧核函数)"
echo "  build/libatanh.so          (host 侧算子注册)"
echo "安装部署可参考 README.md"
