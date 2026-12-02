#!/usr/bin/env bash
#
# add_custom 算子工程编译入口脚本
#
# 用法:
#   bash build.sh
#
# 前置条件:
#   - 已安装 CANN 软件包
#   - 构建目标(ASCEND_SOC_SERIES)已配置在 CMakeLists.txt（默认 ascend910b）
#
# 产物:
#   build/custom_opp_*.run  算子安装包
#
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

# ---- 1. 定位 CANN 软件包路径 ----
CANN_PKG_PATH="${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"

# ---- 2. 加载 CANN 环境变量 ----
if [ -f "${CANN_PKG_PATH}/set_env.sh" ]; then
    # shellcheck disable=SC1090
    source "${CANN_PKG_PATH}/set_env.sh"
    echo "[build] 已加载 CANN 环境变量: ${CANN_PKG_PATH}/set_env.sh"
else
    echo "[build][警告] 未找到 ${CANN_PKG_PATH}/set_env.sh"
    echo "[build][警告] 请确认 CANN 已安装，或通过 -DASCEND_CANN_PACKAGE_PATH=<path> 指定安装路径"
fi

# ---- 3. 清理并创建构建目录 ----
BUILD_DIR="build"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

# ---- 4. CMake 配置 ----
echo "[build] CMake 配置..."
cmake -S . -B "${BUILD_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PKG_PATH}"

# ---- 5. 编译并打包 ----
#   binary : 编译算子二进制相关产物（Host 库 / Tiling 库 / Kernel 二进制 / aclnn API 库）
#   package: 生成算子安装包（.run）
echo "[build] 编译并打包..."
cmake --build "${BUILD_DIR}" --target binary package --parallel 8

echo ""
echo "[build] 完成。算子安装包(.run)位于: ${BUILD_DIR}/"
ls -lh "${BUILD_DIR}"/custom_opp_*.run 2>/dev/null || echo "[build] 未检测到 .run 文件，请检查上方编译日志。"
echo ""
echo "[build] 后续安装与验证:"
echo "    cd ${BUILD_DIR} && ./custom_opp_*.run --install-path=\$HOME/"
echo "    source \$HOME/vendors/customize/bin/set_env.bash"
echo "    bash scripts/run_verify.sh   # 运行端到端验证"
