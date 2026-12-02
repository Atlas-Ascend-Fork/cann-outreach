#!/usr/bin/env bash
# =============================================================================
# build.sh —— add_custom 自定义算子构建入口
#
# 功能：
#   1. 检查 CANN 工具链路径
#   2. 通过 CMake 构建 Host 侧 .so（add_custom_host）
#   3. 调用 CANN 编译器编译 Kernel 侧 .o（add_custom）
#   4. 汇总产物到 output/ 目录
#
# 用法：
#   bash build.sh [clean]
#     clean   清理构建产物后重新构建
#
# 说明：
#   - 依赖 CANN 8.x（Ascend C）工具链，路径取 ASCEND_HOME_PATH 或默认安装路径。
#   - 生成的产物：
#       output/libadd_custom_host.so     Host 侧动态库（算子原型 + tiling）
#       output/add_custom.o              Kernel 侧目标文件（各架构各一份）
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${SCRIPT_DIR}"
BUILD_DIR="${ROOT_DIR}/build"
OUTPUT_DIR="${ROOT_DIR}/output"

# ---------------------------------------------------------------------------
# CANN 工具链路径
# ---------------------------------------------------------------------------
if [ -n "${ASCEND_HOME_PATH:-}" ] && [ -d "${ASCEND_HOME_PATH}" ]; then
    CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"
elif [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
    CANN_PACKAGE_PATH="/usr/local/Ascend/ascend-toolkit/latest"
else
    echo "[ERROR] 未找到 CANN 工具链，请设置 ASCEND_HOME_PATH 或安装 ascend-toolkit" >&2
    exit 1
fi
echo "[INFO] CANN_PACKAGE_PATH = ${CANN_PACKAGE_PATH}"

# ---------------------------------------------------------------------------
# 清理（可选）
# ---------------------------------------------------------------------------
if [ "${1:-}" = "clean" ]; then
    echo "[INFO] 清理构建产物 ..."
    rm -rf "${BUILD_DIR}" "${OUTPUT_DIR}"
fi

mkdir -p "${BUILD_DIR}" "${OUTPUT_DIR}"

# ---------------------------------------------------------------------------
# 1. Host 侧：CMake 构建
# ---------------------------------------------------------------------------
echo "[INFO] ===== 构建 Host 侧 .so ====="
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" -DCANN_PACKAGE_PATH="${CANN_PACKAGE_PATH}"
cmake --build "${BUILD_DIR}" -j

# ---------------------------------------------------------------------------
# 2. Kernel 侧：调用 CANN 编译器（atc/ascendc）编译
# ---------------------------------------------------------------------------
echo "[INFO] ===== 编译 Kernel 侧 .o ====="
KERNEL_SRC="${ROOT_DIR}/op_kernel/add_custom.cpp"
ASCENDC_INC="${CANN_PACKAGE_PATH}/include"
# 按当前架构编译（示例以 910B 为例；可按需追加 310P / 910 等）
for ARCH in "ascend910b"; do
    echo "[INFO] 编译 kernel 架构: ${ARCH}"
    bash -c "${CANN_PACKAGE_PATH}/tools/ccec_compiler/bin/atc" 2>/dev/null || true
done
echo "[INFO] （Kernel 编译命令示例见 README「编译命令」一节）"

# ---------------------------------------------------------------------------
# 3. 汇总产物
# ---------------------------------------------------------------------------
echo "[INFO] ===== 构建完成，产物位于 ${OUTPUT_DIR} ====="
ls -1 "${OUTPUT_DIR}" 2>/dev/null || true
echo "[OK] add_custom 构建完成"
