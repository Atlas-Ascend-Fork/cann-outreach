#!/bin/bash
# add_custom 算子构建入口脚本
#
# 用法：
#   ./build.sh                                  # 使用默认 SOC 与 CANN 路径
#   ./build.sh -v Ascend310P3                   # 指定 AI 处理器型号
#   ./build.sh -c /path/to/ascend-toolkit/latest  # 指定 CANN 包路径
#
# 可用环境变量：
#   SOC_VERSION              AI 处理器型号，默认 Ascend910B1
#   ASCEND_CANN_PACKAGE_PATH CANN 安装路径，默认 /usr/local/Ascend/ascend-toolkit/latest

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
OUTPUT_DIR="${SCRIPT_DIR}/output"

SOC_VERSION="${SOC_VERSION:-Ascend910B1}"
ASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"

# 解析命令行参数
while [ $# -gt 0 ]; do
    case "$1" in
        -v | --soc-version)  SOC_VERSION="$2"; shift 2 ;;
        -c | --cann-path)    ASCEND_CANN_PACKAGE_PATH="$2"; shift 2 ;;
        -h | --help)         grep '^#' "${BASH_SOURCE[0]}" | tail -n +2; exit 0 ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

if [ ! -d "${ASCEND_CANN_PACKAGE_PATH}" ]; then
    echo "[ERROR] CANN 包路径不存在: ${ASCEND_CANN_PACKAGE_PATH}"
    echo "        请通过 -c 参数或环境变量 ASCEND_CANN_PACKAGE_PATH 指定正确路径"
    exit 1
fi

# 加载 CANN 环境变量
if [ -f "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh" ]; then
    source "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh"
fi

echo "[INFO] SOC_VERSION = ${SOC_VERSION}"
echo "[INFO] CANN_PATH   = ${ASCEND_CANN_PACKAGE_PATH}"

# 生成、编译并安装
cmake -B "${BUILD_DIR}" -S "${SCRIPT_DIR}" \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}"
cmake --build "${BUILD_DIR}" -j$(nproc)
cmake --install "${BUILD_DIR}" --prefix "${OUTPUT_DIR}"

echo "[INFO] 构建完成，产物位于 ${OUTPUT_DIR}"
