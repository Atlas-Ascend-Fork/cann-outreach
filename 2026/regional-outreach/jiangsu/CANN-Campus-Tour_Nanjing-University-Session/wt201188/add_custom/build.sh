#!/bin/bash
#
# AddCustom 算子工程编译入口脚本
#
# 用法:
#   ./build.sh            # 编译并打包算子工程（在 build/ 下生成 .run 安装包）
#   ./build.sh -p         # 编译打包后自动执行安装包，部署算子到 ${ASCEND_OPP_PATH}
#   ./build.sh -t <soc>   # 指定 AI 处理器系列（默认 ascend910b，须与 AddConfig 一致）
#   ./build.sh -c         # 清理 build 目录
#   ./build.sh -h         # 查看帮助
#
# 前置条件: 已加载 CANN 环境变量
#   source /usr/local/Ascend/cann/set_env.sh   # 或你的 CANN 安装路径
#
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

BUILD_TYPE="Release"
SOC_SERIES="ascend910b"
DO_INSTALL=false
DO_CLEAN=false

usage() {
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
}

while getopts "pt:ch" opt; do
    case ${opt} in
        p) DO_INSTALL=true ;;
        t) SOC_SERIES="${OPTARG}" ;;
        c) DO_CLEAN=true ;;
        h) usage; exit 0 ;;
        *) echo "未知参数: -${opt}，使用 -h 查看帮助"; exit 1 ;;
    esac
done

if ${DO_CLEAN}; then
    rm -rf build
    echo "已清理 build 目录"
    exit 0
fi

# 1. 检查 CANN 环境变量
if [ -z "${ASCEND_HOME_PATH}" ] && [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "[错误] 未检测到 CANN 环境变量 ASCEND_HOME_PATH。"
    echo "       请先执行: source /usr/local/Ascend/cann/set_env.sh（或你的 CANN 安装路径）"
    exit 1
fi
echo "[1/3] CANN 环境变量检查通过 (ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME}})"

# 2. CMake 配置
echo "[2/3] CMake 配置（构建目标: ${SOC_SERIES}）"
cmake -S . -B build -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" -DASCEND_SOC_SERIES="${SOC_SERIES}"

# 3. 编译并打包
echo "[3/3] 编译并打包算子工程..."
cmake --build build --target binary --parallel 8
cmake --build build --target package --parallel 8

RUN_PKG="$(ls build/custom_opp_*.run 2>/dev/null | head -n 1 || true)"
if [ -z "${RUN_PKG}" ]; then
    echo "[警告] 未在 build/ 下找到算子安装包，请检查上方构建日志"
    exit 1
fi
echo "编译完成，算子安装包: ${RUN_PKG}"

# 4. （可选）安装算子包
if ${DO_INSTALL}; then
    echo "开始安装算子包: ${RUN_PKG}（默认部署到 \${ASCEND_OPP_PATH}/vendors/customize/）"
    chmod +x "${RUN_PKG}"
    "${RUN_PKG}"
    echo "安装完成。算子已部署到: ${ASCEND_OPP_PATH:-/usr/local/Ascend/cann/opp}/vendors/customize/"
    echo "后续如需直接调用单算子 API，可设置:"
    echo "  export LD_LIBRARY_PATH=${ASCEND_OPP_PATH:-/usr/local/Ascend/cann/opp}/vendors/customize/op_api/lib:\$LD_LIBRARY_PATH"
fi
