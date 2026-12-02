#!/bin/bash
# Relu 算子编译脚本（在安装了 CANN 的 Linux 主机上运行，CANN >= 8.0.RC1）
# 若在本机 Windows 下生成后拷到 Linux，请先执行：dos2unix build.sh
set -e
cd "$(dirname "$0")"

# 加载 CANN 环境变量（如安装路径不同请修改）
source /usr/local/Ascend/cann/set_env.sh

rm -rf build
cmake -S . -B build
cmake --build build --target binary package --parallel 8

echo ""
echo "编译完成，算子安装包位于 build/ 目录："
ls -l build/*.run
echo ""
echo "下一步：部署算子包（aclnn 调用前必须执行）："
echo "  ./build/*.run"
echo "  export LD_LIBRARY_PATH=\$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:\$LD_LIBRARY_PATH"
