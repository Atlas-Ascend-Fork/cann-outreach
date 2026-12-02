#!/usr/bin/env bash
# =============================================================================
# gcd123 算子构建入口
#
# 用法:
#   bash build.sh
#   bash build.sh --soc_version=ascend910b --build_type=Release
#
# 说明:
#   - 需要已配置 CANN 环境 (source $ASCEND_HOME_PATH/set_env.sh)，
#     或已设置 CANN_PATH / ASCEND_HOME_PATH 环境变量。
#   - 构建产物输出到 build/ 目录 (不属于交付内容)。
# =============================================================================
set -euo pipefail

# ------------------------- 参数解析 -------------------------
SOC_VERSION="ascend910b"
BUILD_TYPE="Release"

for arg in "$@"; do
    case "$arg" in
        --soc_version=*) SOC_VERSION="${arg#*=}" ;;
        --build_type=*)  BUILD_TYPE="${arg#*=}" ;;
        -h|--help)
            echo "用法: bash build.sh [--soc_version=<soc>] [--build_type=<Release|Debug>]"
            echo "  --soc_version   Ascend SoC 版本 (默认 ascend910b)"
            echo "  --build_type    构建类型 (默认 Release)"
            exit 0
            ;;
        *)
            echo "[ERROR] 未知参数: $arg" >&2
            exit 1
            ;;
    esac
done

# ------------------------- 环境检查 -------------------------
load_cann_env() {
    if [ -n "${CANN_PATH:-}" ] && [ -f "${CANN_PATH}/ascend-toolkit/set_env.sh" ]; then
        # shellcheck disable=SC1091
        source "${CANN_PATH}/ascend-toolkit/set_env.sh"
        return 0
    fi
    if [ -n "${ASCEND_HOME_PATH:-}" ] && [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
        # shellcheck disable=SC1091
        source "${ASCEND_HOME_PATH}/set_env.sh"
        return 0
    fi
    if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
        # shellcheck disable=SC1091
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
        return 0
    fi
    return 1
}

if ! load_cann_env; then
    echo "[ERROR] 未找到 CANN 环境。" >&2
    echo "        请先执行: source <CANN>/ascend-toolkit/set_env.sh" >&2
    echo "        或设置 CANN_PATH / ASCEND_HOME_PATH 环境变量后重试。" >&2
    exit 1
fi
echo "[INFO] CANN 环境已加载 (CANN_PATH=${CANN_PATH:-${ASCEND_HOME_PATH}})"

# ------------------------- 构建 -------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# 清理旧的构建产物
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

CANN_ROOT="${CANN_PATH:-${ASCEND_HOME_PATH}}"

cmake "${SCRIPT_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DCANN_PKG_ROOT="${CANN_ROOT}"

MAKE_JOBS="$(nproc 2>/dev/null || echo 4)"
make -j"${MAKE_JOBS}"

echo "=============================================================="
echo "[INFO] 构建完成。"
echo "  Host  侧算子库: ${BUILD_DIR}/op_host/"
echo "  Kernel 侧内核 : ${BUILD_DIR}/op_kernel/"
echo "=============================================================="
