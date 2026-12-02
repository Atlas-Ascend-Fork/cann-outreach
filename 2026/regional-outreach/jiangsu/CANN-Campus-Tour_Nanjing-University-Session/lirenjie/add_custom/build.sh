#!/bin/bash
# =============================================================================
# add_custom 算子构建入口
#
# 用法:
#   source /usr/local/Ascend/ascend-toolkit/latest/set_env.bash   # 加载 CANN 环境 (路径按实际调整)
#   ./build.sh                          # 默认 ascend910b
#   ./build.sh -h ascend310p3           # 指定 AI 处理器型号
#
# 输出产物 (build/output/):
#   add_custom.o               kernel 目标文件
#   libadd_custom_tiling.so    host 侧 tiling 库
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# CANN 安装路径: 优先使用环境变量, 否则回退默认路径
if [ -z "${ASCEND_HOME_PATH}" ]; then
    export ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi
echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] CANN 安装目录不存在: ${ASCEND_HOME_PATH}"
    echo "        请先 source set_env.bash 加载 CANN 环境, 或手动导出 ASCEND_HOME_PATH"
    exit 1
fi

# AI 处理器型号 (默认 ascend910b, 按实际设备调整)
SOC_NAME="ascend910b"
while getopts "h:" opt; do
    case ${opt} in
        h) SOC_NAME=${OPTARG} ;;
        *) echo "用法: $0 [-h SOC_NAME]"; exit 1 ;;
    esac
done
echo "[INFO] SOC_NAME = ${SOC_NAME}"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${SCRIPT_DIR}" -DCMAKE_BUILD_TYPE=Release -DSOC_NAME="${SOC_NAME}"
make -j"$(nproc 2>/dev/null || echo 4)"

echo ""
echo "[OK] 构建完成, 产物位于 ${BUILD_DIR}/output/ :"
ls -l "${BUILD_DIR}/output/"
