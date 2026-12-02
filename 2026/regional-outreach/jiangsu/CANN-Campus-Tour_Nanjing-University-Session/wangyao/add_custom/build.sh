#!/usr/bin/env bash
# =============================================================================
# build.sh — add_custom 算子工程编译入口
#
# 用法：
#   bash build.sh                        # 默认 SoC = ascend910b，并行度 = nproc
#   bash build.sh --soc=ascend910b       # 指定 SoC（ascend910b / ascend910_93）
#   bash build.sh -j16                   # 指定并行编译任务数
#   bash build.sh --build-type=Debug     # Release（默认）/ Debug
#   bash build.sh --clean                # 删除 build/ 与 build_out/
#
# 前置条件：已安装 CANN 工具链（含 bisheng 编译器与 ascendc_kernel_cmake），
#           并已执行 source ${ASCEND_HOME_PATH}/set_env.sh
# =============================================================================
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BUILD_DIR="${ROOT_DIR}/build"
OUT_DIR="${ROOT_DIR}/build_out"

SOC_VERSION="${ASCEND_COMPUTE_UNIT:-ascend910b}"
JOBS=$(nproc 2>/dev/null || echo 4)
BUILD_TYPE="Release"
DO_CLEAN=0
VERBOSE=""

usage() {
    cat <<'EOF'
Usage: bash build.sh [options]

Options:
  --soc=<soc_version>  目标 SoC 型号，默认 ascend910b（可选 ascend910_93）
  -j<N>                并行编译任务数，默认取 nproc
  --build-type=<type>  Release（默认）/ Debug
  --clean              仅清理 build/ 与 build_out/ 后退出
  --verbose            输出完整编译命令
  -h, --help           打印本帮助
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc=*)         SOC_VERSION="${1#*=}" ;;
        --soc)           SOC_VERSION="$2"; shift ;;
        -j*)             JOBS="${1#-j}" ;;
        --build-type=*)  BUILD_TYPE="${1#*=}" ;;
        --clean)         DO_CLEAN=1 ;;
        --verbose)       VERBOSE="--verbose" ;;
        -h|--help)       usage; exit 0 ;;
        *)
            echo "[ERROR] unknown option: $1" >&2
            usage
            exit 1
            ;;
    esac
    shift
done

if [[ "${DO_CLEAN}" == "1" ]]; then
    rm -rf "${BUILD_DIR}" "${OUT_DIR}"
    echo "[INFO] cleaned: ${BUILD_DIR}, ${OUT_DIR}"
    exit 0
fi

# ------------------------------------------------------------------ 环境检查
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for candidate in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/latest; do
        if [[ -f "${candidate}/set_env.sh" ]]; then
            ASCEND_HOME_PATH="${candidate}"
            break
        fi
    done
fi

if [[ -z "${ASCEND_HOME_PATH:-}" || ! -d "${ASCEND_HOME_PATH}" ]]; then
    echo "[ERROR] ASCEND_HOME_PATH 未设置或路径不存在。" >&2
    echo "        请先执行 source /usr/local/Ascend/ascend-toolkit/set_env.sh" >&2
    exit 1
fi

echo "[INFO] ASCEND_HOME_PATH : ${ASCEND_HOME_PATH}"
echo "[INFO] SOC_VERSION      : ${SOC_VERSION}"
echo "[INFO] BUILD_TYPE       : ${BUILD_TYPE}"
echo "[INFO] JOBS             : ${JOBS}"

# ------------------------------------------------------------------ 配置 + 编译
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DCMAKE_INSTALL_PREFIX="${OUT_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
    -DASCEND_COMPUTE_UNIT="${SOC_VERSION}" \
    ${VERBOSE}

cmake --build "${BUILD_DIR}" --parallel "${JOBS}"
cmake --install "${BUILD_DIR}"

# ------------------------------------------------------------------ 结果提示
echo ""
echo "[INFO] 编译完成，产物目录：${OUT_DIR}"
find "${OUT_DIR}" -maxdepth 3 -type f \( -name "*.a" -o -name "*.so" -o -name "*.o" \) 2>/dev/null || true
echo "[INFO] Host 侧算子库   : ${OUT_DIR}/lib/libadd_custom_op_host.a"
echo "[INFO] Kernel 侧静态库 : ${OUT_DIR}/lib/libadd_custom_kernel.a"
echo "[INFO] 若要供 aclnn 单算子调用，需安装自定义算子包 custom_opp_*.run（见 README 第六节）。"
