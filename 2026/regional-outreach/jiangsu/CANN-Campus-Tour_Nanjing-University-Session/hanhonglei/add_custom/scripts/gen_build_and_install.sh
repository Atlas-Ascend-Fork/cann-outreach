#!/bin/bash
# ==============================================================================
# 构建并安装 add_custom 自定义算子包
# 由 build.sh 调用:
#   $1 - 目标型号 (如 Ascend910B1 / Ascend910 / Ascend310P3, 可为空)
#   $2 - 构建输出目录 build_out
# ==============================================================================

set -e

TARGET_SOC=$1
BUILD_OUT_DIR=$2

if [ -z "${BUILD_OUT_DIR}" ]; then
    echo "[ERROR] usage: gen_build_and_install.sh <target_soc> <build_out_dir>"
    exit 1
fi

if [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
    export ASCEND_HOME_PATH
fi

echo "[INFO] start cmake configure..."
cmake -B "${BUILD_OUT_DIR}/build" \
      -S . \
      -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" \
      -DCMAKE_BUILD_TYPE=Release

echo "[INFO] start build..."
cmake --build "${BUILD_OUT_DIR}/build" -j8

echo "[INFO] start packaging custom op..."
# 使用 CANN 自带的算子打包脚本生成 run包:
#   build_out/venti/custom_opp_*.run
if [ -n "${TARGET_SOC}" ]; then
    bash "${ASCEND_HOME_PATH}/bin/pack" \
        -o "${BUILD_OUT_DIR}/venti" \
        -t "${TARGET_SOC}" \
        -i "${BUILD_OUT_DIR}" \
        -c cust
else
    bash "${ASCEND_HOME_PATH}/bin/pack" \
        -o "${BUILD_OUT_DIR}/venti" \
        -i "${BUILD_OUT_DIR}" \
        -c cust
fi

echo "[INFO] install custom op package..."
RUN_PKG=$(ls "${BUILD_OUT_DIR}/venti"/custom_opp_*.run 2>/dev/null | head -n 1)
if [ -n "${RUN_PKG}" ]; then
    bash "${RUN_PKG}"
    echo "[INFO] custom op package installed: ${RUN_PKG}"
else
    echo "[WARN] no custom_opp_*.run generated, please check build log"
fi
