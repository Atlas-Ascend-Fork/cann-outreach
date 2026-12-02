#!/usr/bin/env bash
# =============================================================================
# add_custom 算子 —— 构建入口
#
# 用法：
#   1) 先 source CANN 环境：
#        source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   2) 执行本脚本：
#        ./build.sh
# =============================================================================
set -euo pipefail

# ------------------------------- 环境检查 -------------------------------
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "[ERROR] ASCEND_HOME_PATH 未设置。请先 source CANN 的 set_env.sh：" >&2
    echo "    source /usr/local/Ascend/ascend-toolkit/set_env.sh" >&2
    exit 1
fi
echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# ------------------------------- 配置与构建 -------------------------------
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j "$(nproc)"

echo "[OK] add_custom 构建完成，产物位于 ${BUILD_DIR}/"
echo "     - build/libadd_custom_host.so  (Host 侧算子注册与 tiling)"
echo "     - build/add_custom.o           (AI Core kernel 目标文件)"
