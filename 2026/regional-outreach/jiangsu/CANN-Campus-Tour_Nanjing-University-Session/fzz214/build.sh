#!/bin/bash
# ---------------------------------------------------------------------------
# gcd123 自定义算子编译脚本
#
# 用法：
#   bash build.sh                          # NPU 侧编译（默认，需 CANN 环境）
#   bash build.sh --soc-version=Ascend910B1
#   bash build.sh --test                   # 本机 CPU 逻辑验证（仅需 g++）
#   bash build.sh --clean                  # 清理构建产物
#
# 环境要求（NPU 编译）：
#   已安装 CANNToolkit，且 export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
#   或安装于默认路径 /usr/local/Ascend/ascend-toolkit/latest
# ---------------------------------------------------------------------------
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
SOC_VERSION="Ascend910B1"

# ---------------- 参数解析 ----------------
for arg in "$@"; do
    case "${arg}" in
        --soc-version=*) SOC_VERSION="${arg#*=}" ;;
        --test)          RUN_TEST=1 ;;
        --clean)         RUN_CLEAN=1 ;;
        -h|--help)       SHOW_HELP=1 ;;
        *) echo "未知参数: ${arg}"; exit 1 ;;
    esac
done

if [ "${SHOW_HELP}" = "1" ]; then
    grep '^#' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 0
fi

# ---------------- 清理 ----------------
if [ "${RUN_CLEAN}" = "1" ]; then
    rm -rf "${BUILD_DIR}" "${SCRIPT_DIR}/test/verify_gcd123" "${SCRIPT_DIR}/test/verify_gcd123.exe"
    echo "已清理构建产物。"
    exit 0
fi

# ---------------- CPU 逻辑验证 ----------------
if [ "${RUN_TEST}" = "1" ]; then
    command -v g++ >/dev/null 2>&1 || { echo "错误：未找到 g++，无法进行 CPU 验证。"; exit 1; }
    echo "==> 编译并运行 CPU 逻辑验证..."
    g++ -O2 -std=c++14 -o "${SCRIPT_DIR}/test/verify_gcd123" "${SCRIPT_DIR}/test/verify_gcd123.cpp"
    "${SCRIPT_DIR}/test/verify_gcd123"
    exit $?
fi

# ---------------- NPU 侧编译 ----------------
# 定位 CANN 软件包
if [ -z "${ASCEND_HOME_PATH}" ]; then
    for p in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/ascend-toolkit; do
        if [ -d "${p}" ]; then
            export ASCEND_HOME_PATH="${p}"
            break
        fi
    done
fi
if [ -z "${ASCEND_HOME_PATH}" ] || [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "错误：未找到 CANN 软件包路径，请先执行："
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    echo "或 export ASCEND_HOME_PATH=<CANN 安装路径>"
    exit 1
fi
echo "==> CANN 路径: ${ASCEND_HOME_PATH}（SoC: ${SOC_VERSION}）"

# 加载 CANN 环境变量
if [ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]; then
    source "${ASCEND_HOME_PATH}/bin/setenv.bash" || true
elif [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh || true
fi

command -v cmake >/dev/null 2>&1 || { echo "错误：未找到 cmake，请先安装（建议 3.16+）。"; exit 1; }

echo "==> CMake 配置..."
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DCMAKE_BUILD_TYPE=Release

echo "==> 编译中..."
cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo "==> 编译完成，产物："
find "${BUILD_DIR}" -maxdepth 3 -type f \( -name "*.so" -o -name "*.o" \) -print
echo "提示：正式交付建议使用 msopgen 生成完整工程打包（详见 README.md）。"
