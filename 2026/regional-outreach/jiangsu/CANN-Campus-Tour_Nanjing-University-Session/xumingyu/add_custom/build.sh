#!/bin/bash
# =============================================================================
# add_custom 算子构建入口
#   用法：bash build.sh
#   前置：已 source <CANN 安装目录>/set_env.sh（如 /usr/local/Ascend/ascend-toolkit/set_env.sh）
# =============================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build"

# ---------- 1. 环境检查 ----------
if [ -z "${ASCEND_HOME_PATH}" ] && [ -z "${ASCEND_HOME}" ]; then
    echo "[ERROR] 未检测到 ASCEND_HOME_PATH / ASCEND_HOME。"
    echo "        请先执行： source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi
echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH:-$ASCEND_HOME}"

command -v cmake >/dev/null 2>&1 || { echo "[ERROR] 未找到 cmake"; exit 1; }

# ---------- 2. 构建 ----------
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake .. -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc 2>/dev/null || echo 4)"

# ---------- 3. 结果 ----------
echo "=============================================="
echo "[INFO] 构建完成，产物目录：${BUILD_DIR}"
find "${BUILD_DIR}" -maxdepth 2 -name "*.so" -o -maxdepth 2 -name "*.a" | sed 's/^/[OUT ] /'
echo "=============================================="
