#!/usr/bin/env bash
# =============================================================================
# add_custom 自定义算子构建入口脚本
#
# 用法:
#   ./build.sh                   # 默认构建目标 ascend910b
#   ./build.sh -t ascend910b     # 指定构建目标（AI 处理器系列）
#   ./build.sh -c                # 清理 build 目录后重新构建
#
# 依赖:
#   1. CANN 软件包（提供 npu_op_* CMake 接口），并已 source 环境
#      （即 ASCEND_HOME_PATH 已设置），例如:
#          source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   2. cmake >= 3.19
#
# 产物:
#   ./build/custom_opp_*.run     算子安装包
#   安装: ./build/custom_opp_*.run
#   （安装到 $ASCEND_OPP_PATH/vendors/customize/）
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

SOC_SERIES="ascend910b"
CLEAN=0

while getopts "t:c" opt; do
    case ${opt} in
        t) SOC_SERIES=${OPTARG} ;;
        c) CLEAN=1 ;;
        *) echo "用法: $0 [-t soc_series] [-c]"; exit 1 ;;
    esac
done

# ---- 1. 环境检查 -------------------------------------------------------------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 环境变量 ASCEND_HOME_PATH 未设置，请先 source CANN 环境，例如:"
    echo "        source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

if ! command -v cmake >/dev/null 2>&1; then
    echo "[ERROR] 未找到 cmake，请先安装 cmake（版本 >= 3.19）。"
    exit 1
fi

# ---- 2. 清理（可选） ----------------------------------------------------------
if [ "${CLEAN}" -eq 1 ] && [ -d build ]; then
    echo "[INFO] 清理 build 目录..."
    rm -rf build
fi

# ---- 3. CMake 配置 ------------------------------------------------------------
echo "[INFO] CMake 配置（构建目标: ${SOC_SERIES}）..."
cmake -S . -B build -DASCEND_SOC_SERIES="${SOC_SERIES}"

# ---- 4. 编译并打包 -------------------------------------------------------------
echo "[INFO] 开始编译..."
cmake --build build --target binary package --parallel 8

echo ""
echo "================ 构建成功 ================"
RUN_PKG="$(ls build/custom_opp_*.run 2>/dev/null || true)"
if [ -n "${RUN_PKG}" ]; then
    echo "算子安装包: ${RUN_PKG}"
    echo "执行 '${RUN_PKG}' 可将算子安装到 \$ASCEND_OPP_PATH/vendors/customize/"
else
    echo "[WARN] 未在 build/ 目录下找到 custom_opp_*.run 安装包，请检查构建日志。"
fi
