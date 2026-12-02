#!/bin/bash
# ============================================================
# add_custom 算子工程编译脚本（CANN 8.x 工程化算子开发方式）
#
# 前置: 已安装 CANN 并加载环境变量（脚本会自动尝试 source set_env.sh）
#
# 用法:
#   ./build.sh [SOC_SERIES] [BUILD_DIR] [PARALLEL]
#
# 参数:
#   SOC_SERIES : AI 处理器系列，如 ascend910b / ascend310p
#                缺省时使用 CMakeLists.txt 中 ASCEND_SOC_SERIES 默认值
#   BUILD_DIR  : 构建目录，默认 <工程根目录>/build
#   PARALLEL   : 并行编译任务数，默认 8
#
# 示例:
#   ./build.sh ascend910b
#   ./build.sh ascend910b ./build 16
# ============================================================

set -e

ROOT_DIR=$(cd "$(dirname "$0")" && pwd)
SOC_SERIES=${1:-}
BUILD_DIR=${2:-${ROOT_DIR}/build}
PARALLEL=${3:-8}

# ---------- 加载 CANN 环境变量 ----------
if [ -n "${ASCEND_HOME_PATH}" ] && [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME_PATH}/set_env.sh"
elif [ -f /usr/local/Ascend/cann/set_env.sh ]; then
    source /usr/local/Ascend/cann/set_env.sh
else
    echo "WARN: 未找到 CANN set_env.sh，请手动 source CANN 环境变量后重试"
fi

# ---------- 构建目标一致性检查 ----------
if [ -n "${SOC_SERIES}" ]; then
    HOST_SOC=$(grep -o 'AddConfig("[^"]*")' "${ROOT_DIR}/op_host/add_custom.cpp" \
               | head -n 1 | sed -n 's/.*AddConfig("\([^"]*\)").*/\1/p')
    if [ -n "${HOST_SOC}" ] && [ "${HOST_SOC}" != "${SOC_SERIES}" ]; then
        echo "WARN: op_host/add_custom.cpp 中 AddConfig(\"${HOST_SOC}\") 与构建目标 ${SOC_SERIES} 不一致"
        echo "      请先同步修改 op_host/add_custom.cpp 中的 AddConfig，否则 Host 侧 Tiling 不会被选中"
    fi
    CMAKE_SOC_ARGS="-DASCEND_SOC_SERIES=${SOC_SERIES}"
else
    CMAKE_SOC_ARGS=""
    echo "INFO: 未指定 SOC_SERIES，使用 CMakeLists.txt 默认构建目标"
fi

# ---------- 配置构建 ----------
echo "==================== [1/2] 配置构建 ===================="
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" ${CMAKE_SOC_ARGS}

# ---------- 编译与打包 ----------
echo "==================== [2/2] 编译与打包 ===================="
cmake --build "${BUILD_DIR}" --target binary package --parallel "${PARALLEL}"

# ---------- 输出结果 ----------
echo "==================== 编译完成 ===================="
if ls "${BUILD_DIR}"/custom_opp_*.run >/dev/null 2>&1; then
    ls -lh "${BUILD_DIR}"/custom_opp_*.run
    echo ""
    echo "下一步: 安装算子包"
    echo "  ${ROOT_DIR}/scripts/install.sh"
else
    echo "ERROR: 未找到 custom_opp_*.run 产物，请检查上方构建日志"
    exit 1
fi
