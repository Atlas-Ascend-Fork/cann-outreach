#!/usr/bin/env bash
# =============================================================================
# add_custom 算子 —— 构建入口
# 功能：
#   1. 检测 / 加载 CANN 环境（ASCEND_HOME_PATH）
#   2. 配置 CMake 并编译 Host 侧（libadd_custom.so）与 Kernel 侧（add_custom_kernel.o）
#   3. 打包为可安装的 opp 包（build/pkg/）
# 用法：
#   bash build.sh             # 构建并打包
#   bash build.sh clean       # 清理构建产物
# 注意：Ascend C / CANN 工具链运行于 Linux 环境（x86_64 或 aarch64）。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
PKG_DIR="${BUILD_DIR}/pkg"

# ---------------------------------------------------------------------------
# 1. 加载 CANN 环境（若未设置）
# ---------------------------------------------------------------------------
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    for cand in \
        "/usr/local/Ascend/ascend-toolkit/set_env.sh" \
        "/usr/local/Ascend/cann/set_env.sh" \
        "$HOME/Ascend/ascend-toolkit/set_env.sh"; do
        if [ -f "${cand}" ]; then
            # shellcheck disable=SC1090
            source "${cand}"
            break
        fi
    done
fi

if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    echo "[ERROR] 未检测到 CANN 环境（ASCEND_HOME_PATH 为空）。" >&2
    echo "        请先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh" >&2
    echo "        或使用: bash scripts/check_env.sh 查看环境摘要。" >&2
    exit 1
fi
echo "[INFO] 使用 CANN: ${ASCEND_HOME_PATH}"

# ---------------------------------------------------------------------------
# clean 子命令
# ---------------------------------------------------------------------------
if [ "${1:-}" = "clean" ]; then
    echo "[INFO] 清理构建产物 ..."
    rm -rf "${BUILD_DIR}"
    echo "[INFO] 清理完成。"
    exit 0
fi

# ---------------------------------------------------------------------------
# 2. 配置 + 构建（Host + Kernel）
# ---------------------------------------------------------------------------
echo "[INFO] 配置 CMake ..."
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}"

echo "[INFO] 编译 Host + Kernel ..."
cmake --build "${BUILD_DIR}" -j

# ---------------------------------------------------------------------------
# 3. 打包 opp（供安装到 CANN）
# ---------------------------------------------------------------------------
echo "[INFO] 打包 opp -> ${PKG_DIR}"
rm -rf "${PKG_DIR}"
mkdir -p "${PKG_DIR}/lib" "${PKG_DIR}/kernel" "${PKG_DIR}/op_proto" "${PKG_DIR}/kernels"

cp "${BUILD_DIR}/op_host/libadd_custom.so" "${PKG_DIR}/lib/"
cp "${BUILD_DIR}/op_kernel/add_custom_kernel.o" "${PKG_DIR}/kernel/"
cp "${SCRIPT_DIR}/op_host/add_custom.json" "${PKG_DIR}/op_proto/"
cp "${SCRIPT_DIR}/op_host/kernels/add_custom.json" "${PKG_DIR}/kernels/"

echo "[INFO] 构建完成。产物："
echo "       Host lib  : ${PKG_DIR}/lib/libadd_custom.so"
echo "       Kernel obj: ${PKG_DIR}/kernel/add_custom_kernel.o"
echo ""
echo "安装到 CANN（使算子可用）："
echo "  sudo cp -r ${PKG_DIR}/* \${ASCEND_HOME_PATH}/opp/"
echo ""
echo "验证（可选）："
echo "  python3 ${SCRIPT_DIR}/scripts/test_add_custom.py"
