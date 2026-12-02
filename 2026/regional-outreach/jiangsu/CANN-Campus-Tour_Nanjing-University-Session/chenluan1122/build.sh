#!/bin/bash
#
# build.sh - AddCustom 自定义算子工程编译入口脚本
#
# 用法:
#   ./build.sh [SOC_SERIES]
#
#   SOC_SERIES: 昇腾芯片型号（如 Ascend910B）。
#               缺省时读取 CMakePresets.json 中的 ASCEND_COMPUTE_UNIT。
#
# 前置条件:
#   1. 已 source CANN 环境:  source /usr/local/Ascend/cann/set_env.sh
#   2. 工程包含 msopgen 生成的 CMakeLists.txt 与 CMakePresets.json
#
# 编译完成后，算子安装包（custom_opp_*.run）输出到 build_out/ 目录，
# 可用 scripts/install.sh 或直接运行 .run 包安装。
#

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${PROJECT_ROOT}/build"
OUTPUT_DIR="${PROJECT_ROOT}/build_out"

# ---------------------------------------------------------------------------
# 1. 环境检查
# ---------------------------------------------------------------------------
if [ -z "${ASCEND_HOME_PKG}" ] && [ -z "${CANN_TOOLKIT_HOME}" ]; then
    echo "错误: 未检测到 CANN 环境（ASCEND_HOME_PKG / CANN_TOOLKIT_HOME 均未设置）。"
    echo "请先执行: source /usr/local/Ascend/cann/set_env.sh"
    exit 1
fi

# ---------------------------------------------------------------------------
# 2. 确定芯片型号
# ---------------------------------------------------------------------------
SOC_SERIES="${1:-}"
if [ -z "${SOC_SERIES}" ] && [ -f "${PROJECT_ROOT}/CMakePresets.json" ]; then
    SOC_SERIES="$(grep -o '"ASCEND_COMPUTE_UNIT"[[:space:]]*:[[:space:]]*"[^"]*"' \
        "${PROJECT_ROOT}/CMakePresets.json" | head -n 1 | sed 's/.*"\([^"]*\)"$/\1/' || true)"
fi
if [ -z "${SOC_SERIES}" ]; then
    echo "错误: 无法确定芯片型号。请显式指定，例如: ./build.sh Ascend910B"
    exit 1
fi
echo ">>> 芯片型号: ${SOC_SERIES}"

# ---------------------------------------------------------------------------
# 3. CMake 配置（构建目录: build/）
# ---------------------------------------------------------------------------
echo ">>> CMake 配置..."
cmake -S "${PROJECT_ROOT}" -B "${BUILD_DIR}" \
    -DASCEND_SOC_SERIES="${SOC_SERIES}" \
    -DCMAKE_BUILD_TYPE=Release

# ---------------------------------------------------------------------------
# 4. 编译
# ---------------------------------------------------------------------------
echo ">>> 编译中..."
cmake --build "${BUILD_DIR}" -j "$(nproc)"

# ---------------------------------------------------------------------------
# 5. 收集算子安装包到 build_out/
# ---------------------------------------------------------------------------
mkdir -p "${OUTPUT_DIR}"
RUN_PKG="$(find "${BUILD_DIR}" -name 'custom_opp_*.run' -type f 2>/dev/null | head -n 1)"
if [ -n "${RUN_PKG}" ]; then
    cp -f "${RUN_PKG}" "${OUTPUT_DIR}/"
    echo ""
    echo "编译完成！算子安装包: ${OUTPUT_DIR}/$(basename "${RUN_PKG}")"
    echo "安装:  ./scripts/install.sh    （或直接运行该 .run 包）"
else
    echo ""
    echo "编译完成！（未在 build/ 中找到 .run 安装包，请检查工程打包配置）"
fi
