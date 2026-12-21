#!/usr/bin/env bash
# add_custom 算子工程构建入口
#
# 前置条件：
#   1. 已安装 CANN（ascend-toolkit），并设置 ASCEND_TOOLKIT_HOME 或 ASCEND_HOME_PATH
#   2. 已安装 cmake >= 3.16 与 make
#
# 用法：
#   bash build.sh            # 完整构建，产物输出到 build/out/
#   bash build.sh clean     # 清理构建目录后重新构建
#   bash build.sh clean     # 仅清理

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

if [[ "${1:-}" == "clean" ]]; then
    echo "cleaning ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
    exit 0
fi

# 检查 CANN 环境
if [[ -z "${ASCEND_TOOLKIT_HOME:-}" && -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "ERROR: ASCEND_TOOLKIT_HOME / ASCEND_HOME_PATH not set; please source CANN environment first." >&2
    echo "  example: source /usr/local/Ascend/ascend-toolkit/set_env.sh" >&2
    exit 1
fi

if ! command -v cmake >/dev/null 2>&1; then
    echo "ERROR: cmake not found; please install cmake >= 3.16" >&2
    exit 1
fi

echo "[1/2] configuring (cmake)"
mkdir -p "${BUILD_DIR}"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH}/ascend-toolkit/latest}"

echo "[2/2] building (make)"
cmake --build "${BUILD_DIR}" -j"$(nproc 2>/dev/null || echo 4)"

echo "build finished. artifacts under: ${BUILD_DIR}/out/"
ls -l "${BUILD_DIR}/out/"
