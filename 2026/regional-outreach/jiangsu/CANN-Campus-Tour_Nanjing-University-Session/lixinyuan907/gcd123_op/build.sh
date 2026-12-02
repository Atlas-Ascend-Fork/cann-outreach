#!/bin/bash
# =============================================================================
# gcd123（Gcd）算子工程构建入口
#
# 用法：
#   ./build.sh                        # 默认 ascend910b，Release 构建
#   ./build.sh --soc=ascend910_93     # 指定目标 SoC
#   ./build.sh -j 8                   # 指定并行编译任务数
#   ./build.sh -c                     # 只清理 build/ 与 build_out/ 后退出
#   ./build.sh -h                     # 查看帮助
#
# 前置条件：
#   1. Linux 环境（CANN 仅支持 Linux），已安装 CANN Toolkit
#   2. 已执行 source ${ASCEND_HOME_PATH}/bin/setenv.bash
#   3. 已安装 cmake（>= 3.16）与 gcc/g++（>= 7.3）
#
# 产物：
#   build_out/libgcd123_op_host.so   Host 侧算子原型 / Tiling 动态库
#   build/                           CMake 中间产物（含 Kernel 侧目标库）
# =============================================================================

set -e
set -o pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build"
OUTPUT_DIR="${SCRIPT_DIR}/build_out"
SOC_VERSION="${GCD123_SOC_VERSION:-ascend910b}"
JOBS=""
CLEAN_ONLY=0

usage() {
    cat <<'EOF'
用法: ./build.sh [选项]

选项:
  -c, --clean          只清理 build/ 与 build_out/，不做编译
  -j <N>               指定并行编译任务数（也可写成 -j8）
      --soc=<SOC>      目标 SoC 版本，可选 ascend910b / ascend910_93，默认 ascend910b
  -h, --help           显示本帮助
EOF
}

# ----------------------------------------------------------------------------
# 1. 参数解析
# ----------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        -c|--clean)
            CLEAN_ONLY=1
            shift
            ;;
        -j)
            if [[ -z "$2" ]]; then
                echo "[ERROR] -j 需要跟并行任务数" >&2
                exit 1
            fi
            JOBS="$2"
            shift 2
            ;;
        -j[0-9]*)
            JOBS="${1#-j}"
            shift
            ;;
        --soc=*)
            SOC_VERSION="${1#*=}"
            shift
            ;;
        --soc)
            if [[ -z "$2" ]]; then
                echo "[ERROR] --soc 需要跟 SoC 版本" >&2
                exit 1
            fi
            SOC_VERSION="$2"
            shift 2
            ;;
        *)
            echo "[ERROR] 未知参数: $1" >&2
            usage
            exit 1
            ;;
    esac
done

case "${SOC_VERSION}" in
    ascend910b|ascend910_93)
        ;;
    *)
        echo "[ERROR] 不支持的 SoC: ${SOC_VERSION}（可选 ascend910b / ascend910_93）" >&2
        exit 1
        ;;
esac

# ----------------------------------------------------------------------------
# 2. 清理
# ----------------------------------------------------------------------------
if [[ "${CLEAN_ONLY}" -eq 1 ]]; then
    rm -rf "${BUILD_DIR}" "${OUTPUT_DIR}"
    echo "[INFO] 已清理: ${BUILD_DIR}"
    echo "[INFO] 已清理: ${OUTPUT_DIR}"
    exit 0
fi

# ----------------------------------------------------------------------------
# 3. 环境检查
# ----------------------------------------------------------------------------
if ! command -v cmake >/dev/null 2>&1; then
    echo "[ERROR] 未找到 cmake，请先安装 cmake（>= 3.16）" >&2
    exit 1
fi

for setup_script in \
    "/usr/local/Ascend/ascend-toolkit/set_env.sh" \
    "/usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash"; do
    if [[ -z "${ASCEND_HOME_PATH}" && -f "${setup_script}" ]]; then
        echo "[INFO] 自动加载 CANN 环境: ${setup_script}"
        # shellcheck disable=SC1090
        source "${setup_script}"
    fi
done

if [[ -z "${ASCEND_HOME_PATH}" ]]; then
    echo "[ERROR] 未检测到 ASCEND_HOME_PATH" >&2
    echo "        请先执行 source <CANN 安装目录>/bin/setenv.bash 再运行本脚本" >&2
    exit 1
fi

echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
echo "[INFO] SoC 版本         = ${SOC_VERSION}"

# ----------------------------------------------------------------------------
# 4. 配置 + 编译
# ----------------------------------------------------------------------------
mkdir -p "${BUILD_DIR}" "${OUTPUT_DIR}"

if [[ -n "${JOBS}" ]]; then
    JOBS_ARG=(-j "${JOBS}")
else
    DETECTED_CPU=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)
    JOBS_ARG=(-j "${DETECTED_CPU}")
fi

echo "[INFO] CMake 配置 ..."
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DGCD123_SOC_VERSION="${SOC_VERSION}"

echo "[INFO] 编译 ..."
cmake --build "${BUILD_DIR}" "${JOBS_ARG[@]}" --target gcd123_package

# ----------------------------------------------------------------------------
# 5. 结果汇总
# ----------------------------------------------------------------------------
echo "[INFO] 构建完成，产物如下："
ls -l "${OUTPUT_DIR}"
echo "[INFO] 下一步可执行验证脚本：./scripts/verify.sh --help"
