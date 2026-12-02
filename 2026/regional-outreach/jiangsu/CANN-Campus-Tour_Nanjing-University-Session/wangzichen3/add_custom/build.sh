#!/bin/bash
# =============================================================================
# add_custom 算子工程构建脚本（构建入口）
#
# 用法：
#   bash build.sh
#   # 或指定构建目标 / CANN 软件包路径：
#   ASCEND_SOC_SERIES=Ascend910B ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann bash build.sh
#
# 产物：
#   build_out/custom_opp_<os>_<arch>.run   （自定义算子 run 安装包）
#
# 安装（编译成功后执行）：
#   source /usr/local/Ascend/cann/set_env.sh
#   ./build_out/custom_opp_*.run                    # 默认安装到 $ASCEND_OPP_PATH/vendors/customize
#   # 或指定安装目录：
#   ./build_out/custom_opp_*.run --install-path=<path>
# =============================================================================
set -e

SCRIPT_PATH=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_PATH}"

# -----------------------------------------------------------------------------
# 1. 环境准备
# -----------------------------------------------------------------------------
# CANN 软件包路径（默认安装路径为 /usr/local/Ascend/cann）
ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann}
# 构建目标（AI处理器系列），需与 op_host/add_custom.cpp 中的 AddConfig 保持一致
ASCEND_SOC_SERIES=${ASCEND_SOC_SERIES:-Ascend910B}

echo "[INFO] CANN 软件包路径: ${ASCEND_CANN_PACKAGE_PATH}"
echo "[INFO] 构建目标 (ASCEND_SOC_SERIES): ${ASCEND_SOC_SERIES}"

if [ ! -d "${ASCEND_CANN_PACKAGE_PATH}" ]; then
    echo "[ERROR] 未找到 CANN 软件包目录: ${ASCEND_CANN_PACKAGE_PATH}"
    echo "        请先安装 CANN，或通过 ASCEND_CANN_PACKAGE_PATH 环境变量指定 CANN 安装路径"
    exit 1
fi

# source CANN 环境变量
if [ -f "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh"
elif [ -f "${ASCEND_CANN_PACKAGE_PATH}/set_env.bash" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_CANN_PACKAGE_PATH}/set_env.bash"
fi

if ! command -v cmake >/dev/null 2>&1; then
    echo "[ERROR] 未找到 cmake，请先安装 cmake 3.16 及以上版本"
    exit 1
fi

# -----------------------------------------------------------------------------
# 2. 清理构建目录并配置
# -----------------------------------------------------------------------------
rm -rf build_out
mkdir -p build_out

cmake -S . -B build_out \
    -DASCEND_SOC_SERIES="${ASCEND_SOC_SERIES}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}" \
    -Dvendor_name=customize

# -----------------------------------------------------------------------------
# 3. 编译与打包
#    binary : 编译算子二进制（Host 侧库 + Kernel）
#    package: 生成算子 run 安装包
# -----------------------------------------------------------------------------
cmake --build build_out --target binary -j"$(nproc)"
cmake --build build_out --target package -j"$(nproc)"

echo ""
echo "[INFO] 构建成功，算子包产物位于 build_out/ 目录："
ls -lh "${SCRIPT_PATH}/build_out/"
echo ""
echo "下一步："
echo "  1. 安装算子包（以默认路径为例）："
echo "     source ${ASCEND_CANN_PACKAGE_PATH}/set_env.sh"
echo "     cd ${SCRIPT_PATH} && ./build_out/custom_opp_*.run"
echo "  2. 验证算子："
echo "     bash ${SCRIPT_PATH}/scripts/run_test.sh"
