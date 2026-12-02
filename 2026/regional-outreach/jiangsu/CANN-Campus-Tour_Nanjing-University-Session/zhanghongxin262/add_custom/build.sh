#!/usr/bin/env bash
# =============================================================================
# add_custom 算子构建入口脚本
#
# 用法:
#   ./build.sh            # 默认: 配置 + 编译
#   ./build.sh clean      # 清理构建产物
#
# 环境:
#   需已安装 CANN 工具包并加载其环境 (source <ASCEND_HOME_PATH>/set_env.sh)，
#   或已导出 ASCEND_HOME_PATH。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

ACTION="${1:-build}"

# ---------- 加载 CANN 环境 ----------
load_cann_env() {
    if [ -n "${ASCEND_HOME_PATH:-}" ]; then
        return 0
    fi
    local candidates=(
        "${HOME}/Ascend/ascend-toolkit/latest"
        "/usr/local/Ascend/ascend-toolkit/latest"
        "/usr/local/Ascend/ascend-toolkit"
    )
    local dir
    for dir in "${candidates[@]}"; do
        if [ -f "${dir}/set_env.sh" ]; then
            # shellcheck disable=SC1091
            source "${dir}/set_env.sh"
            return 0
        fi
    done
    echo "[ERROR] 未找到 CANN 环境。请先执行 source set_env.sh，或导出 ASCEND_HOME_PATH。" >&2
    exit 1
}

case "${ACTION}" in
    clean)
        echo "[INFO] 清理构建产物: ${BUILD_DIR}"
        rm -rf "${BUILD_DIR}"
        ;;
    build)
        load_cann_env
        echo "[INFO] ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-<unset>}"
        mkdir -p "${BUILD_DIR}"
        cd "${BUILD_DIR}"
        cmake "${SCRIPT_DIR}" -DCMAKE_BUILD_TYPE=Release
        cmake --build . -j"$(nproc 2>/dev/null || echo 4)"
        echo "[INFO] 构建完成。产物位于 ${BUILD_DIR}/"
        ;;
    *)
        echo "用法: $0 [build|clean]" >&2
        exit 1
        ;;
esac
