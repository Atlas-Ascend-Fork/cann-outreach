#!/bin/bash
# ============================================================================
# Gcd123 算子构建入口
# ============================================================================
# 用法：
#   ./build.sh                    # 默认 ascend910b4
#   ./build.sh ascend910b4        # 指定 SoC
#   ./build.sh clean              # 仅清理 build/ 与 build_out/
#
# 前置条件（Linux + 已安装 CANN 开发套件）：
#   export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
#   source ${ASCEND_TOOLKIT_HOME}/bin/setenv.bash
#
# 产物：
#   build_out/custom_opp_<soc>_<os>.run   —— 算子安装包，执行即可安装
#   安装后可用 scripts/run_test.sh 做端到端验证
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
OUT_DIR="${SCRIPT_DIR}/build_out"

# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------
SOC_VERSION="ascend910b4"
for arg in "$@"; do
    case "${arg}" in
        clean)
            echo "[build] 清理构建产物 ..."
            rm -rf "${BUILD_DIR}" "${OUT_DIR}"
            echo "[build] 完成"
            exit 0
            ;;
        -h|--help)
            sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            SOC_VERSION="${arg}"
            ;;
    esac
done

# ---------------------------------------------------------------------------
# 环境检查
# ---------------------------------------------------------------------------
if [ -z "${ASCEND_TOOLKIT_HOME:-}" ]; then
    if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
        export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
    else
        echo "[build] 错误：ASCEND_TOOLKIT_HOME 未设置，且未找到默认 CANN 安装路径。" >&2
        echo "[build] 请先执行： source \${ASCEND_TOOLKIT_HOME}/bin/setenv.bash" >&2
        exit 1
    fi
fi

if [ -f "${ASCEND_TOOLKIT_HOME}/bin/setenv.bash" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_TOOLKIT_HOME}/bin/setenv.bash"
fi

for cmd in cmake python3 make; do
    if ! command -v "${cmd}" >/dev/null 2>&1; then
        echo "[build] 错误：未找到 ${cmd}，请先安装。" >&2
        exit 1
    fi
done

echo "[build] SOC_VERSION        = ${SOC_VERSION}"
echo "[build] ASCEND_TOOLKIT_HOME = ${ASCEND_TOOLKIT_HOME}"

# ---------------------------------------------------------------------------
# 配置 + 编译 + 打包
# ---------------------------------------------------------------------------
mkdir -p "${BUILD_DIR}" "${OUT_DIR}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DSOC_VERSION="${SOC_VERSION}" \
      -DASCEND_PATH="${ASCEND_TOOLKIT_HOME}" \
      -DCMAKE_INSTALL_PREFIX="${OUT_DIR}" \
      -DCMAKE_SKIP_RPATH=TRUE

cmake --build "${BUILD_DIR}" --target binary -j"$(nproc)"
cmake --build "${BUILD_DIR}" --target package -j"$(nproc)"

echo ""
echo "[build] 构建完成。"
PKG_LIST=$(find "${OUT_DIR}" "${BUILD_DIR}" -maxdepth 2 -name 'custom_opp_*.run' 2>/dev/null || true)
if [ -n "${PKG_LIST}" ]; then
    echo "[build] 算子安装包："
    echo "${PKG_LIST}"
    echo "[build] 安装：./custom_opp_*.run"
else
    echo "[build] 未找到 custom_opp_*.run，请检查上面的 CMake 输出。" >&2
    exit 1
fi
