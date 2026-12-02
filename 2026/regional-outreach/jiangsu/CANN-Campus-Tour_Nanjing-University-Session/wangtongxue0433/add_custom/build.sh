#!/bin/bash
# =============================================================================
# add_custom 算子构建入口脚本
#
# 用法:
#   1. 先 source CANN 环境变量，例如:
#        source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   2. 执行本脚本:
#        ./build.sh
#   芯片型号可通过环境变量 SOC 覆盖，默认 Ascend910B:
#        SOC=Ascend910 ./build.sh
#
# 构建产物 (位于 ./build 目录):
#   - libadd_custom_tiling.so   Host 侧 tiling 共享库
#   - kernel/add_custom.o       Kernel 侧 Ascend C 编译产物
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# 1. 检查 CANN 环境
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未检测到 ASCEND_HOME_PATH，请先 source CANN 环境变量，例如:"
    echo "        source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

# 2. 芯片型号（可由环境变量 SOC 覆盖）
export SOC="${SOC:-Ascend910B}"
echo "[INFO] 构建 add_custom，芯片型号: ${SOC}"

# 3. 配置并构建
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake "${SCRIPT_DIR}" -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION="${SOC}"
make -j"$(nproc 2>/dev/null || echo 4)"

# 4. 展示构建产物
echo "============================================================"
echo "[OK] 构建完成，产物位于 ${BUILD_DIR}/ :"
find "${BUILD_DIR}" -type f \( -name "*.so" -o -name "*.o" -o -name "*.cbin" \) | sort
echo "============================================================"
echo "可执行验证脚本: python3 ${SCRIPT_DIR}/scripts/verify.py"
