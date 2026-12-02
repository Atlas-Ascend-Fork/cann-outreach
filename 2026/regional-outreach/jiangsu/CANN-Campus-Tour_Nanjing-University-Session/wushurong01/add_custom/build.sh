#!/bin/bash
# AddCustom (add_custom) 算子构建入口
#
# 用法:
#   1. source $ASCEND_HOME_PATH/set_env.sh
#   2. ./build.sh
#
# 构建完成后，算子产物安装到:
#   $ASCEND_HOME_PATH/custom_install/ascendc/ops
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

if [ -z "${ASCEND_HOME_PATH:-}" ] || [ ! -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    echo "[ERROR] ASCEND_HOME_PATH 未设置，请先执行: source \$ASCEND_HOME_PATH/set_env.sh" >&2
    exit 1
fi

INSTALL_DIR="${ASCEND_HOME_PATH}/custom_install"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cmake -S "${SCRIPT_DIR}" \
      -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}"

cmake --build "${BUILD_DIR}" --parallel "$(nproc)"
cmake --install "${BUILD_DIR}"

echo "[OK] 构建完成，算子已安装到: ${INSTALL_DIR}/ascendc/ops"
echo "[NEXT] 设置自定义算子路径后执行验证: "
echo "       export ASCEND_CUSTOM_OPP_PATH=${INSTALL_DIR}/ascendc/ops"
echo "       ${SCRIPT_DIR}/scripts/run_validate.sh"
