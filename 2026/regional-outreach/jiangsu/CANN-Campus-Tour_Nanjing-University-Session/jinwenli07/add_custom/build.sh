#!/usr/bin/env bash
# =============================================================================
# add_custom 构建入口脚本
#
# 功能：
#   1. 校验 CANN 环境变量（ASCEND_HOME_PATH）
#   2. 配置并执行 CMake 构建（Host + Kernel + 打包）
#   3. 输出构建结果与算子包路径
#
# 用法：
#   bash build.sh            # 默认 Release 构建
#   bash build.sh -c         # 先清理旧构建产物再构建
#   bash build.sh -j 8       # 指定并行任务数
#   bash build.sh -d         # Debug 构建
#   bash build.sh -h         # 查看帮助
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
BUILD_TYPE="Release"
JOBS=4
CLEAN_BEFORE_BUILD=0

usage() {
    cat <<'EOF'
用法: bash build.sh [选项]

选项:
  -c           构建前清理旧产物 (rm -rf build/)
  -j <N>       并行任务数 (默认 4)
  -d           使用 Debug 构建 (默认 Release)
  -h           显示本帮助
EOF
}

# -----------------------------------------------------------------------------
# 解析参数
# -----------------------------------------------------------------------------
while getopts "cj:dh" opt; do
    case "${opt}" in
        c) CLEAN_BEFORE_BUILD=1 ;;
        j) JOBS="${OPTARG}" ;;
        d) BUILD_TYPE="Debug" ;;
        h) usage; exit 0 ;;
        *) usage; exit 1 ;;
    esac
done

# -----------------------------------------------------------------------------
# 1. 校验 CANN 环境
# -----------------------------------------------------------------------------
if [[ -z "${ASCEND_HOME_PATH:-}" && -z "${ASCEND_TOOLKIT_HOME:-}" ]]; then
    echo "[build.sh] ERROR: ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME 未设置。"
    echo "[build.sh] 请先加载 CANN 环境，例如："
    echo "            source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

CANN_HOME="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME}}"
echo "[build.sh] CANN 根目录: ${CANN_HOME}"

# -----------------------------------------------------------------------------
# 2. 可选：清理旧产物
# -----------------------------------------------------------------------------
if [[ "${CLEAN_BEFORE_BUILD}" -eq 1 ]]; then
    echo "[build.sh] 清理旧构建目录: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
fi

# -----------------------------------------------------------------------------
# 3. 配置
# -----------------------------------------------------------------------------
echo "[build.sh] CMake 配置 (${BUILD_TYPE}) ..."
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"

# -----------------------------------------------------------------------------
# 4. 构建
# -----------------------------------------------------------------------------
echo "[build.sh] 开始构建 (并行 ${JOBS}) ..."
cmake --build "${BUILD_DIR}" -j "${JOBS}"

# -----------------------------------------------------------------------------
# 5. 结果
# -----------------------------------------------------------------------------
PKG_DIR="${BUILD_DIR}/pkg/add_custom"
if [[ ! -f "${PKG_DIR}/kernel/add_custom_kernel.o" ]]; then
    echo "[build.sh] ERROR: 未生成 Kernel 产物: ${PKG_DIR}/kernel/add_custom_kernel.o"
    exit 1
fi

echo ""
echo "[build.sh] 构建成功！"
echo "[build.sh] 算子包路径: ${PKG_DIR}"
echo "[build.sh] 可用 'cp -r ${PKG_DIR} \${ASCEND_HOME_PATH}/opp/vendors/' 安装算子。"
echo "[build.sh] 验证方法: bash scripts/run_test.sh"
