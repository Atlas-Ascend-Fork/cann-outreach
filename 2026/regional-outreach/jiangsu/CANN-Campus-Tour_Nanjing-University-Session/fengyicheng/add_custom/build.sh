#!/usr/bin/env bash
# add_custom 算子构建入口。
# 用法：
#   bash build.sh
#   bash build.sh --clean
# 可选环境变量：
#   ASCEND_HOME_PATH  CANN 安装路径；未设置时自动查找常见路径
#   SOC_VERSION       目标芯片，默认 ascend910b
#   THREADS           并行编译线程数，默认取 CPU 核数
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${PROJECT_DIR}/build"
SOC_VERSION="${SOC_VERSION:-ascend910b}"
THREADS="${THREADS:-$(nproc 2>/dev/null || echo 4)}"

if [[ "${1:-}" == "--clean" ]]; then
    rm -rf "${BUILD_DIR}"
    echo "Removed ${BUILD_DIR}"
    exit 0
fi

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for candidate in /usr/local/Ascend/cann /usr/local/Ascend/ascend-toolkit/latest; do
        if [[ -d "${candidate}" ]]; then
            export ASCEND_HOME_PATH="${candidate}"
            break
        fi
    done
fi

if [[ -z "${ASCEND_HOME_PATH:-}" || ! -d "${ASCEND_HOME_PATH}" ]]; then
    echo "ERROR: CANN 未找到。请先执行 source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    echo "       或设置 ASCEND_HOME_PATH 后重试。"
    exit 1
fi

echo "[add_custom] CANN : ${ASCEND_HOME_PATH}"
echo "[add_custom] SoC  : ${SOC_VERSION}"
echo "[add_custom] Build: ${BUILD_DIR}"

mkdir -p "${BUILD_DIR}"

cmake -S "${PROJECT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_COMPUTE_UNIT="${SOC_VERSION}"

cmake --build "${BUILD_DIR}" \
    --target all binary package \
    -- -j"${THREADS}"

KERNEL_OBJECT="$(find "${BUILD_DIR}" -path '*op_kernel*binary*' -name '*.o' -print -quit)"
PACKAGE_FILE="$(find "${BUILD_DIR}" -maxdepth 1 -name 'custom_opp_*.run' -print -quit)"

if [[ -z "${KERNEL_OBJECT}" ]]; then
    echo "ERROR: 未找到 Ascend C kernel 目标文件，请检查上方编译日志。"
    exit 1
fi

if [[ -z "${PACKAGE_FILE}" ]]; then
    echo "ERROR: 未生成 custom_opp_*.run 算子包，请检查上方编译日志。"
    exit 1
fi

echo "[add_custom] Kernel : ${KERNEL_OBJECT}"
echo "[add_custom] Package: ${PACKAGE_FILE}"
echo "[add_custom] 安装命令: bash \"${PACKAGE_FILE}\" --install-path=\"${ASCEND_HOME_PATH}/opp\""
