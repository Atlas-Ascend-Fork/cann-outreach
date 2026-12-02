#!/bin/bash
# ===========================================================================
# build.sh —— AddCustom 算子工程编译入口脚本
#
# 功能：
#   1. 定位 CANN 软件包并加载其环境变量；
#   2. 执行 CMake 配置（find_package(ASC) 加载 CANN 提供的 npu_op_* 编译接口）；
#   3. 执行 CMake 编译与打包，生成可部署的自定义算子安装包 custom_opp_*.run。
#
# 用法：
#   ./build.sh                 # 编译并打包（默认）
#   ./build.sh binary          # 仅编译 kernel 二进制（调试用）
#
# 环境变量（可选）：
#   ASCEND_HOME / ASCEND_CANN_PACKAGE_PATH : CANN 软件包安装路径
#                                            （默认 /usr/local/Ascend/ascend-toolkit/latest）
#   ASCEND_SOC_SERIES                      : 目标昇腾 AI 处理器系列
#                                            （默认 Ascend910B，请通过 npu-smi info 查询）
#
# 编译成功后：
#   build_out/ 目录下生成 custom_opp_<os>_<arch>.run 安装包，
#   执行 ./build_out/custom_opp_*.run 即可将算子部署到当前环境算子库。
# ===========================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_DIR}"

# ---------------------------------------------------------------------------
# 1. 定位 CANN 软件包安装路径
# ---------------------------------------------------------------------------
CANN_PATH="${ASCEND_HOME:-${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
if [ ! -d "${CANN_PATH}" ]; then
    echo "[ERROR] 未找到 CANN 软件包路径: ${CANN_PATH}"
    echo "        请设置 ASCEND_HOME 环境变量指向 CANN 安装目录，或修改本脚本中的默认路径。"
    exit 1
fi
export ASCEND_CANN_PACKAGE_PATH="${CANN_PATH}"
echo "[INFO] CANN 软件包路径 : ${CANN_PATH}"

# ---------------------------------------------------------------------------
# 2. 加载 CANN 环境变量
# ---------------------------------------------------------------------------
if [ -f "${CANN_PATH}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${CANN_PATH}/set_env.sh"
fi

# ---------------------------------------------------------------------------
# 3. 确定目标昇腾 AI 处理器系列
#    需与 op_host/add_custom.cpp 中 AddConfig 的型号保持一致
# ---------------------------------------------------------------------------
SOC_SERIES="${ASCEND_SOC_SERIES:-Ascend910B}"
echo "[INFO] 目标 AI 处理器系列: ${SOC_SERIES}"

# ---------------------------------------------------------------------------
# 4. CMake 配置
# ---------------------------------------------------------------------------
BUILD_DIR="${SCRIPT_DIR}/build_out"
mkdir -p "${BUILD_DIR}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}" \
    -DASCEND_SOC_SERIES="${SOC_SERIES}" \
    -DCMAKE_BUILD_TYPE=Release

# ---------------------------------------------------------------------------
# 5. CMake 编译 + 打包
#    target 说明：binary = 仅编译 kernel 二进制；package = 编译并生成 run 安装包
# ---------------------------------------------------------------------------
TARGET="package"
if [ -n "$1" ]; then
    TARGET="$1"
fi
cmake --build "${BUILD_DIR}" --target "${TARGET}" --parallel 16

echo "[INFO] 编译完成。"
if [ "${TARGET}" = "package" ]; then
    RUN_PKG=$(ls "${BUILD_DIR}"/custom_opp_*.run 2>/dev/null | head -n 1 || true)
    if [ -n "${RUN_PKG}" ]; then
        echo "[INFO] 自定义算子安装包已生成: ${RUN_PKG}"
        echo "       执行 ./$(basename "${RUN_PKG}") 可将其部署到当前环境算子库"
        echo "       （或通过 --install-path=<path> 指定安装目录）。"
    fi
fi
