#!/usr/bin/env bash
# =============================================================================
# AtanhCustom 算子工程构建入口
#
#   用法：./build.sh [Debug|Release]      默认 Release
#   前提：已 source CANN Toolkit 的 set_env.sh（导出 ASCEND_HOME_PATH）
#   产物：build/libatanh_custom_host.so
#         build/libatanh_custom_kernel_fp16.so
# =============================================================================
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BUILD_TYPE=${1:-Release}
BUILD_DIR="${SCRIPT_DIR}/build"

echo "==> [1/4] 检查 CANN 环境"
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "[ERROR] 未检测到 ASCEND_HOME_PATH"
    echo "        请先执行：source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi
echo "    ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

echo "==> [2/4] 检查构建工具"
if ! command -v cmake >/dev/null 2>&1; then
    echo "[ERROR] 未找到 cmake，请安装 cmake 3.16 及以上版本"
    exit 1
fi
echo "    cmake = $(cmake --version | head -n 1)"

echo "==> [3/4] 配置工程（${BUILD_TYPE}）"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"

echo "==> [4/4] 编译"
JOBS=$(command -v nproc >/dev/null 2>&1 && nproc || echo 4)
cmake --build "${BUILD_DIR}" -- -j"${JOBS}"

echo
echo "==> 构建完成，产物位于 ${BUILD_DIR}"
ls -l "${BUILD_DIR}"/libatanh_custom_*.so 2>/dev/null || true
echo
echo "提示：提交作业时只需提交源码，不要提交 build/ 目录及其产物。"
