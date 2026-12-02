#!/bin/bash
# add_custom 算子工程构建入口
# 用法：./build.sh [SOC版本]
#   例：./build.sh ascend910b3
# 编译成功后在 build_out/ 下生成 custom_opp_<os>_<arch>.run 算子安装包。

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build_out"
SOC_VERSION="${1:-${ASCEND_SOC_SERIES:-ascendxxx}}"   # 默认 ascendxxx，请按实际型号替换

# 加载 CANN 环境变量（按实际安装路径调整）
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
elif [ -f /usr/local/Ascend/cann/set_env.sh ]; then
    source /usr/local/Ascend/cann/set_env.sh
fi

echo "==> 配置工程（SOC: ${SOC_VERSION}）"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DASCEND_SOC_SERIES="${SOC_VERSION}"

echo "==> 编译算子工程"
cmake --build "${BUILD_DIR}" --target binary package -j"$(nproc)"

echo "==> 编译完成，算子安装包位于：${BUILD_DIR}/custom_opp_*.run"
