#!/bin/bash
# AddCustom 算子一键编译脚本
# 用法: ./build.sh
set -e

# 加载 CANN 环境变量：请根据实际 CANN 安装路径修改
# CANN 9.x (CANN Kit):  /usr/local/Ascend/cann/set_env.sh
# CANN 8.x:             /usr/local/Ascend/ascend-toolkit/set_env.sh
CANN_SET_ENV="${CANN_SET_ENV:-/usr/local/Ascend/cann/set_env.sh}"
if [ ! -f "${CANN_SET_ENV}" ]; then
    echo "[ERROR] 找不到 CANN 环境脚本: ${CANN_SET_ENV}"
    echo "        请设置 CANN_SET_ENV 环境变量指向实际的 set_env.sh"
    exit 1
fi
source "${CANN_SET_ENV}"

# 编译（如目标芯片不是 ascend910b，请通过 -DASCEND_SOC_SERIES 指定，
# 并同步修改 op_host/add_custom.cpp 中的 AddConfig 取值）
cmake -S . -B build -DASCEND_SOC_SERIES="${ASCEND_SOC_SERIES:-ascend910b}"
cmake --build build --target binary package --parallel 8

echo ""
echo "[OK] 编译完成，算子安装包位于: build/custom_opp_*.run"
echo "     部署命令: ./build/custom_opp_*.run"
