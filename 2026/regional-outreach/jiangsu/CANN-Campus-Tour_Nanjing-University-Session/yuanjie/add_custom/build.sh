#!/usr/bin/env bash
# =============================================================================
# build.sh —— add_custom 自定义算子构建入口
#
# 功能：
#   1. 检查 CANN 环境（ASCEND_HOME_PATH / bisheng 编译器）；
#   2. 调用 CMake 编译 Kernel（add_custom_kernel.o）与 Host tiling 库
#      （libadd_custom_tiling.so）；
#   3. 将产物整理到标准 op 目录布局 build/package/，便于验证脚本加载：
#        build/package/
#        ├── kernel/add_custom_kernel.o
#        └── host/libadd_custom_tiling.so
#
# 用法：
#   ./build.sh            # 默认 Release 构建
#   ./build.sh -d         # Debug 构建
#   ./build.sh -c         # 清理构建目录后重新构建
#
# 前置条件：
#   source <ascend-toolkit>/set_env.sh   # 导出 ASCEND_HOME_PATH 等环境变量
# =============================================================================
set -euo pipefail

# ---------------------------------------------------------------------------
# 0. 定位工程根目录（脚本所在目录），保证任意路径下可执行
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_TYPE="Release"
NEED_CLEAN=0

while getopts "dc" opt; do
    case "${opt}" in
        d) BUILD_TYPE="Debug" ;;
        c) NEED_CLEAN=1 ;;
        *) echo "用法: $0 [-d] [-c]"; exit 2 ;;
    esac
done

# ---------------------------------------------------------------------------
# 1. 环境检查
# ---------------------------------------------------------------------------
echo "========== add_custom 构建开始 (Build Type: ${BUILD_TYPE}) =========="

if [ -z "${ASCEND_HOME_PATH:-}" ] || [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未检测到 CANN 环境（ASCEND_HOME_PATH 未设置或目录不存在）。"
    echo "[HINT]  请先执行: source <ascend-toolkit>/set_env.sh"
    exit 1
fi
echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

if ! command -v cmake >/dev/null 2>&1; then
    echo "[ERROR] 未找到 cmake，请先安装 CMake >= 3.16。"
    exit 1
fi

# ---------------------------------------------------------------------------
# 2. 清理（可选）
# ---------------------------------------------------------------------------
BUILD_DIR="${SCRIPT_DIR}/build"
if [ "${NEED_CLEAN}" -eq 1 ]; then
    echo "[INFO] 清理旧构建目录: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
fi

# ---------------------------------------------------------------------------
# 3. CMake 配置 + 编译
# ---------------------------------------------------------------------------
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
cmake --build "${BUILD_DIR}" --parallel

# ---------------------------------------------------------------------------
# 4. 整理算子产物目录（标准 op 目录布局，供验证脚本/框架加载）
# ---------------------------------------------------------------------------
PKG_DIR="${BUILD_DIR}/package"
mkdir -p "${PKG_DIR}/kernel" "${PKG_DIR}/host"

cp -f "${BUILD_DIR}/kernel/add_custom_kernel.o"        "${PKG_DIR}/kernel/"
cp -f "${BUILD_DIR}/host/libadd_custom_tiling.so"      "${PKG_DIR}/host/"

echo "============================================================"
echo "构建完成！产物目录布局："
echo "  ${PKG_DIR}/kernel/add_custom_kernel.o"
echo "  ${PKG_DIR}/host/libadd_custom_tiling.so"
echo "============================================================"
echo ""
echo "下一步验证："
echo "  python3 scripts/test_add_custom.py --op-dir ${PKG_DIR}"
