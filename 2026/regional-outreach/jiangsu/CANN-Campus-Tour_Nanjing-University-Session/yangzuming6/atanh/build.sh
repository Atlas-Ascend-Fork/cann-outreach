#!/bin/bash
# ==============================================================
# Atanh 自定义算子编译脚本
# 用法: bash build.sh          (需先 source CANN 的 setenv.bash)
# 依赖: CANN Toolkit (msopgen / cmake / ccec)
# ==============================================================
set -e

CUR_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR=${CUR_DIR}/build_out

# ---------- 0. 环境检查 ----------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi
if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未找到 CANN Toolkit, 请先执行: source ${ASCEND_HOME_PATH}/../set_env.bash"
    exit 1
fi
source ${ASCEND_HOME_PATH}/bin/setenv.bash 2>/dev/null || true

# ---------- 1. 用 msopgen 生成标准脚手架 ----------
rm -rf ${BUILD_DIR}
mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}
msopgen gen -i ${CUR_DIR}/atanh.json -f ai_core_onnx -out ${BUILD_DIR}

# ---------- 2. 覆盖为自研实现 ----------
cp -f ${CUR_DIR}/op_host/atanh_tiling.h  ${BUILD_DIR}/op_host/
cp -f ${CUR_DIR}/op_host/atanh.cpp       ${BUILD_DIR}/op_host/
cp -f ${CUR_DIR}/op_kernel/atanh.cpp     ${BUILD_DIR}/op_kernel/

# ---------- 3. 编译 ----------
cd ${BUILD_DIR}
bash build.sh

echo ""
echo "=============================================="
echo " 编译成功!"
echo " 算子包: ${BUILD_DIR}/build_out/*.run"
echo " 部署:   cd ${BUILD_DIR}/build_out && ./custom_opp_*.run"
echo "=============================================="
