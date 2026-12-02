#!/bin/bash
##############################################################################
# Relu 算子工程构建入口脚本
#
# 用法：
#   bash build.sh                   # 默认构建目标 ascend910b
#   bash build.sh -s ascend310p     # 指定目标 AI 处理器系列
#   bash build.sh -c build_out      # 指定构建输出目录
#
# 构建成功后在构建目录生成算子安装包：
#   build/custom_opp_<os>_<arch>.run
##############################################################################
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_DIR}"

# ---------- 构建参数 ----------
SOC_SERIES="ascend910b"   # 目标 AI 处理器系列（需与 op_host/relu.cpp 中 AddConfig 注册型号一致）
BUILD_DIR="build"         # 构建输出目录

usage() {
    echo "用法: bash build.sh [-s <ascendxxx>] [-c <build_dir>] [-h]"
    echo "  -s  目标 AI 处理器系列，如 ascend910b / ascend310p（默认 ascend910b）"
    echo "  -c  构建输出目录（默认 build）"
    echo "  -h  显示本帮助"
}

while getopts "s:c:h" opt; do
    case ${opt} in
        s) SOC_SERIES=${OPTARG} ;;
        c) BUILD_DIR=${OPTARG} ;;
        h) usage; exit 0 ;;
        *) usage; exit 1 ;;
    esac
done

# ---------- CANN 环境检查 ----------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    # 未配置环境时尝试默认安装路径
    for candidate in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/cann; do
        if [ -f "${candidate}/set_env.sh" ]; then
            source "${candidate}/set_env.sh"
            break
        fi
    done
fi

if [ -z "${ASCEND_HOME_PATH}" ] || [ ! -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    echo "[ERROR] 未检测到 CANN 工具包环境。" >&2
    echo "        请先执行 source <CANN安装路径>/set_env.sh，或设置 ASCEND_HOME_PATH 环境变量。" >&2
    exit 1
fi
echo "[INFO] CANN 工具包路径: ${ASCEND_HOME_PATH}"
echo "[INFO] 构建目标: ${SOC_SERIES}"

# ---------- CMake 配置 ----------
cmake -S . -B "${BUILD_DIR}" \
    -DASCEND_SOC_SERIES="${SOC_SERIES}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"

# ---------- 编译与打包 ----------
# binary：编译算子二进制相关产物；package：生成算子安装包
cmake --build "${BUILD_DIR}" --target binary package --parallel "$(nproc)"

echo ""
echo "[INFO] 构建成功。算子安装包: ${SCRIPT_DIR}/${BUILD_DIR}/custom_opp_*.run"
echo "[INFO] 下一步: ./${BUILD_DIR}/custom_opp_*.run  安装算子包"
