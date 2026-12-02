#!/usr/bin/env bash
# ============================================================================
# atanh 算子工程 —— 构建入口
#
# 用法：
#   bash build.sh            # 默认使用环境变量 ASCEND_HOME
#   ASCEND_HOME=/path/to/ascend-toolkit/latest bash build.sh
#
# 前置条件：
#   1. 已安装 CANN 并执行过 source <ascend-toolkit>/set_env.sh
#   2. 目标设备为 Ascend 310 / 910 系列（支持 Ascend C 向量算子）
# ============================================================================
set -euo pipefail

# 工程根目录 = 本脚本所在目录
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# CANN 安装路径（优先环境变量，缺省为官方默认安装位置）
ASCEND_HOME="${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"

# 若当前 shell 尚未加载 CANN 环境，则自动 source set_env.sh
if [ ! -f "${ASCEND_HOME}/set_env.sh" ]; then
    echo "[WARN] ${ASCEND_HOME}/set_env.sh not found, please ensure CANN is installed." >&2
fi
# shellcheck disable=SC1091
[ -f "${ASCEND_HOME}/set_env.sh" ] && source "${ASCEND_HOME}/set_env.sh"

# 校验关键工具
if ! command -v cmake >/dev/null 2>&1; then
    echo "[ERROR] cmake not found. Please install cmake >= 3.10." >&2
    exit 1
fi

BUILD_DIR="${PROJECT_ROOT}/build"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

echo "==> Configuring (ASCEND_HOME=${ASCEND_HOME})"
cmake "${PROJECT_ROOT}" -DASCEND_HOME="${ASCEND_HOME}"

echo "==> Building"
make -j"$(nproc 2>/dev/null || echo 4)"

echo ""
echo "==> Build finished. Artifacts under: ${BUILD_DIR}"
echo "    - libatanh_host.so   (host tiling library)"
echo "    - atanh_kernel.so    (kernel library, produced by asc_opc)"
echo "    - atanh.def / atanh.json (operator registration files)"
echo ""
echo "Next: copy build/ artifacts into \$ASCEND_HOME/opp/<site>/ or run"
echo "      'bash scripts/test_atanh.py' to verify on the NPU."
