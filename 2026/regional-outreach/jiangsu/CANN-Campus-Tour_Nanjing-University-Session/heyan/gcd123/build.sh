#!/bin/bash
#
# gcd123 算子工程编译入口脚本
#
# 用法:
#   ./build.sh                       # 默认编译（构建目标 ascend910b）
#   ./build.sh --soc ascend910b      # 指定 AI 处理器系列（需与 op_host/gcd123.cpp 中 AddConfig 一致）
#   ./build.sh --parallel 16         # 指定并行度（默认 nproc）
#   ./build.sh --clean               # 清理编译产物后退出
#   ./build.sh -h                    # 显示帮助
#
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

BUILD_DIR="build"
SOC_SERIES="ascend910b"
DO_CLEAN=0
PARALLEL="$(nproc 2>/dev/null || echo 8)"

# ---------------- 参数解析 ----------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc)
            SOC_SERIES="$2"; shift 2 ;;
        --soc=*)
            SOC_SERIES="${1#*=}"; shift ;;
        --parallel)
            PARALLEL="$2"; shift 2 ;;
        --clean)
            DO_CLEAN=1; shift ;;
        -h|--help)
            sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)
            echo "未知参数: $1（-h 查看用法）" >&2; exit 1 ;;
    esac
done

if [[ ${DO_CLEAN} -eq 1 ]]; then
    rm -rf "${BUILD_DIR}"
    echo "已清理编译产物: ${BUILD_DIR}"
    exit 0
fi

# ---------------- CANN 环境检查 ----------------
if [[ -z "${ASCEND_TOOLKIT_INSTALL_DIR:-}" && -z "${ASCEND_HOME_PATH:-}" ]]; then
    for p in /usr/local/Ascend/cann /usr/local/Ascend/ascend-toolkit; do
        if [[ -f "${p}/set_env.sh" ]]; then
            # shellcheck disable=SC1091
            source "${p}/set_env.sh"
            break
        fi
    done
fi
if [[ -z "${ASCEND_TOOLKIT_INSTALL_DIR:-}" && -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "错误: 未检测到 CANN 环境，请先执行: source /usr/local/Ascend/cann/set_env.sh" >&2
    exit 1
fi
echo "CANN 环境: ${ASCEND_TOOLKIT_INSTALL_DIR:-${ASCEND_HOME_PATH}}"
echo "构建目标: ${SOC_SERIES}"

# ---------------- 编译 ----------------
cmake -S . -B "${BUILD_DIR}" -DASCEND_SOC_SERIES="${SOC_SERIES}" || exit 1
cmake --build "${BUILD_DIR}" --target binary package --parallel "${PARALLEL}" || exit 1

# ---------------- 产物信息 ----------------
echo "----------------------------------------"
echo "编译完成，算子安装包（.run）:"
RUN_PKG="$(find "${BUILD_DIR}" -name 'custom_opp_*.run' -print | head -1)"
if [[ -n "${RUN_PKG}" ]]; then
    echo "  ${RUN_PKG}"
    echo ""
    echo "部署: bash scripts/install.sh（或直接 bash ${RUN_PKG}）"
else
    echo "  未找到 custom_opp_*.run，请检查 build 目录输出" >&2
    exit 1
fi
