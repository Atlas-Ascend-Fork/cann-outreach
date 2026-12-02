#!/bin/bash
# =============================================================================
# build.sh - add_custom 算子构建入口脚本
#
# 用法：
#   ./build.sh                     # 默认：目标 Ascend910B，产物输出到 ./build
#   ./build.sh -t Ascend310B       # 指定目标 AI 处理器系列
#   ./build.sh -b my_build         # 指定构建目录
#
# 前置条件：
#   - 已安装 CANN 软件包（含 ASC CMake modules，提供 npu_op_* 接口）；
#   - 运行前请先加载 CANN 环境变量（脚本内会尝试自动 source set_env.sh）。
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

# 默认参数。
SOC_SERIES="Ascend910B"
BUILD_DIR="build"

# 解析命令行参数。
while getopts "t:b:h" opt; do
    case ${opt} in
        t) SOC_SERIES="${OPTARG}" ;;
        b) BUILD_DIR="${OPTARG}" ;;
        h)
            grep '^#' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) echo "Unknown option: -${OPTARG}" >&2; exit 1 ;;
    esac
done

# 加载 CANN 环境变量（若尚未加载）。
CANN_HOME="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit}"
if [ -f "${CANN_HOME}/set_env.sh" ]; then
    # shellcheck disable=SC1090
    source "${CANN_HOME}/set_env.sh"
else
    echo "[WARN] 未找到 ${CANN_HOME}/set_env.sh，请确认 CANN 环境已加载。" >&2
fi

echo "==> SOC series  : ${SOC_SERIES}"
echo "==> Build dir   : ${BUILD_DIR}"

# 配置。
cmake -S . -B "${BUILD_DIR}" \
    -DASCEND_SOC_SERIES="${SOC_SERIES}" \
    -DCMAKE_BUILD_TYPE=Release

# 编译。
cmake --build "${BUILD_DIR}" -j"$(nproc 2>/dev/null || echo 4)"

echo "==> 构建完成，算子包输出目录: ${SCRIPT_DIR}/${BUILD_DIR}"
