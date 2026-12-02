#!/usr/bin/env bash
# AddCustom 算子编译脚本
# 运行环境：已安装 CANN 工具包的 Linux 机器
set -e

cd "$(dirname "$0")"

# 未加载 CANN 环境变量时，尝试加载默认路径
if [ -z "${ASCEND_HOME_PATH:-}" ] && [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

cmake -S . -B build
cmake --build build --target binary package --parallel 8

echo "======================================================"
echo "编译完成，算子安装包位于 build/ 目录："
ls -lh build/*.run 2>/dev/null || true
echo ""
echo "部署算子包："
echo "  ./build/custom_opp_*.run"
echo ""
echo "部署后设置单算子 API 库路径（参考 README.md）："
echo "  export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:\$LD_LIBRARY_PATH"
echo "======================================================"
