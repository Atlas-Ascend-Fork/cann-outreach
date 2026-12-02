#!/usr/bin/env bash
# =============================================================================
# InplaceRsqrt 算子构建入口
#
# 用法:
#   ./build.sh                      # 默认 SOC (ascend910b)
#   SOC=ascend910_9391 ./build.sh   # 指定目标 AI 处理器系列
#
# 前置条件:
#   - Linux 环境 (CANN 算子构建工具链不支持在 Windows 上直接编译)
#   - 已安装 CANN 工具包, ASCEND_HOME_PATH 指向 Ascend toolkit 目录
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

SOC="${SOC:-ascend910b}"
BUILD_DIR="${SCRIPT_DIR}/build"

# ---------- 1. 检查 CANN 环境 ----------
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    # 尝试常见默认安装路径
    for p in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/ascend-toolkit; do
        if [[ -d "${p}" ]]; then
            export ASCEND_HOME_PATH="${p}"
            break
        fi
    done
fi
if [[ -z "${ASCEND_HOME_PATH:-}" || ! -d "${ASCEND_HOME_PATH}" ]]; then
    echo "[build.sh] 错误: 未找到 CANN 工具包 (ASCEND_HOME_PATH 为空或目录不存在)。" >&2
    echo "[build.sh] 请先设置, 例如:" >&2
    echo "           export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest" >&2
    exit 1
fi
if [[ ! -d "${ASCEND_HOME_PATH}/tools/cmake/cmake_modules" ]]; then
    echo "[build.sh] 警告: ${ASCEND_HOME_PATH}/tools/cmake/cmake_modules 不存在," >&2
    echo "              请确认 ASCEND_HOME_PATH 指向 Ascend toolkit 根目录。" >&2
fi

echo "[build.sh] ASCEND_HOME_PATH  = ${ASCEND_HOME_PATH}"
echo "[build.sh] ASCEND_SOC_SERIES = ${SOC}"

# ---------- 2. CMake 配置 + 构建 ----------
CORES="$(nproc 2>/dev/null || echo 4)"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_SOC_SERIES="${SOC}" \
    -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" \
    -DCMAKE_BUILD_TYPE=Release

cmake --build "${BUILD_DIR}" -j "${CORES}"

echo "[build.sh] 构建完成。"
echo "[build.sh] 算子包产物位于: ${BUILD_DIR}/ 下 (见上方打包步骤输出),"
echo "              可用 scripts/run_test.sh 进行功能验证。"
