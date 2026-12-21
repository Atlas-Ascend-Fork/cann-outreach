#!/bin/bash
# add_custom 算子工程构建入口脚本
# 用法:
#   ./build.sh                # 缺省构建目标 ascend910b，并行 8
#   ./build.sh -S ascend310b  # 指定 AI 处理器系列
#   ./build.sh -j 4            # 指定并行编译数
# 注意: 需先 source ${ASCEND_TOOLKIT_HOME}/bin/set_env.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
SOC_SERIES="ascend910b"
JOBS=8

while getopts "S:j:h" opt; do
    case ${opt} in
        S) SOC_SERIES="${OPTARG}" ;;
        j) JOBS="${OPTARG}" ;;
        h)
            echo "Usage: $0 [-S <soc_series>] [-j <jobs>]"
            echo "  -S  AI processor series, default: ascend910b"
            echo "  -j  parallel build jobs, default: 8"
            exit 0
            ;;
        *) exit 1 ;;
    esac
done

if [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "[ERROR] ASCEND_TOOLKIT_HOME is not set."
    echo "        Please run: source /usr/local/Ascend/ascend-toolkit/latest/bin/set_env.sh"
    exit 1
fi

echo "[INFO] Build target : ${SOC_SERIES}"
echo "[INFO] Build dir     : ${BUILD_DIR}"
echo "[INFO] Parallel jobs : ${JOBS}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DASCEND_SOC_SERIES="${SOC_SERIES}"
cmake --build "${BUILD_DIR}" --target binary package --parallel "${JOBS}"

echo "[INFO] Build finished. Artifacts are under: ${BUILD_DIR}"
ls -1 "${BUILD_DIR}"/*.run 2>/dev/null || true
