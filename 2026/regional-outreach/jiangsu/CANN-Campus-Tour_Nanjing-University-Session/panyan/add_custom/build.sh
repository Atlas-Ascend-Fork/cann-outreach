#!/usr/bin/env bash
# =============================================================================
# add_custom 算子工程编译入口脚本
#
# 标准流程中, 工程骨架(含 CMakePresets.json / cmake/ / framework/ 等)由
# `msopgen gen` 按 CANN 版本自动生成。本脚本演示标准编译三步:
#   1) CMake 配置   2) 编译   3) 打包
# 若你已通过 msopgen 生成了工程, 请优先使用其自动生成的 build.sh。
#
# 用法:
#   bash build.sh [--soc ascend910b] [--cann /path/to/ascend-toolkit/latest]
#
# 环境变量:
#   ASCEND_HOME_PATH   CANN 安装路径(未指定 --cann 时使用)
#   SOC_VERSION         AI 处理器型号(未指定 --soc 时使用), 默认 ascend910b
# =============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

# 解析参数
while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc) SOC_VERSION="$2"; shift 2 ;;
        --cann) CANN_PATH="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: bash build.sh [--soc ascend910b] [--cann /path/to/ascend-toolkit/latest]"
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

SOC_VERSION="${SOC_VERSION:-ascend910b}"
CANN_PATH="${CANN_PATH:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"

# 0) 前置: 设置 CANN 环境变量
if [[ ! -f "${CANN_PATH}/set_env.sh" ]]; then
    echo "[ERROR] CANN set_env.sh not found under: ${CANN_PATH}" >&2
    echo "        请指定 --cann 或设置 ASCEND_HOME_PATH" >&2
    exit 1
fi
# shellcheck disable=SC1090
set +u
source "${CANN_PATH}/set_env.sh"
set -u

# 1) 清理并创建构建目录
rm -rf build build_out
mkdir -p build

# 2) CMake 配置
#    读取工程根目录 CMakeLists.txt, 其中需设置 ASCEND_CANN_PACKAGE_PATH 为本机
#    CANN 安装路径, 如 /usr/local/Ascend/latest
cmake \
    -S "${ROOT_DIR}" \
    -B "${ROOT_DIR}/build" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}" \
    -DASCEND_COMPUTE_UNIT="${SOC_VERSION}" \
    -DCMAKE_BUILD_TYPE=Release

# 3) 编译
cmake --build "${ROOT_DIR}/build" --parallel "$(nproc)"

# 4) 打包(产出 custom_opp_<os>_<arch>.run)
echo "================ build success ================"
echo "自定义算子安装包: ${ROOT_DIR}/build_out/custom_opp_*.run"