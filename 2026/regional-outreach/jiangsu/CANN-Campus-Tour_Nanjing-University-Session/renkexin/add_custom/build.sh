#!/usr/bin/env bash
# =============================================================================
# add_custom 算子构建入口
#
# 用法：
#   ./build.sh [ascend_soc_series]
#   例： ./build.sh ascend910b
#
# 说明：
#   - 前置条件：已加载 CANN 环境（CANN_HOME 已设置），例如：
#         source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   - 构建产物输出到 ./build/（该目录为构建产物，不属于交付源码目录）。
#   - 参数 ascend_soc_series 必须与 op_host/add_custom.cpp 中
#     AICore().AddConfig("<series>") 的字符串保持一致；不一致时算子无法
#     在目标芯片上正确编译/匹配。
# =============================================================================
set -euo pipefail

SOC_SERIES="${1:-ascend910b}"

if [[ -z "${CANN_HOME:-}" ]]; then
    echo "[ERROR] 未检测到 CANN_HOME，请先加载 CANN 环境。" >&2
    echo "        例：source /usr/local/Ascend/ascend-toolkit/set_env.sh" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

NUM_JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

echo "[INFO] 构建目标 SOC_SERIES=${SOC_SERIES}"
echo "[INFO] 源码目录 =${SCRIPT_DIR}"
echo "[INFO] 构建目录 =${BUILD_DIR}"

# 1) CMake 配置
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_SOC_SERIES="${SOC_SERIES}" \
    -DCMAKE_BUILD_TYPE=Release

# 2) 编译
cmake --build "${BUILD_DIR}" -j "${NUM_JOBS}"

echo "[OK] 构建完成，产物位于 ${BUILD_DIR}/"
