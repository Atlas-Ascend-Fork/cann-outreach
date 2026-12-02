#!/bin/bash
# InplaceRsqrt 算子一键编译脚本
#   用法: ./build.sh            默认 ascend910b
#         ASCEND_COMPUTE_UNIT=ascend910b1 ./build.sh
set -e

CURRENT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${CURRENT_DIR}"

if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未找到 ASCEND_HOME_PATH，请先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

COMPUTE_UNIT=${ASCEND_COMPUTE_UNIT:-ascend910b}
JOBS=$(nproc 2>/dev/null || echo 8)

echo "[INFO] CANN      : ${ASCEND_HOME_PATH}"
echo "[INFO] COMPUTE   : ${COMPUTE_UNIT}"
echo "[INFO] BUILD DIR : ${CURRENT_DIR}/build"

rm -rf "${CURRENT_DIR}/build"

cmake -S "${CURRENT_DIR}" -B "${CURRENT_DIR}/build" \
    -DASCEND_COMPUTE_UNIT="${COMPUTE_UNIT}" \
    -DCMAKE_PREFIX_PATH="${ASCEND_HOME_PATH}"

cmake --build "${CURRENT_DIR}/build" -j"${JOBS}"

echo "[INFO] 编译完成，产物位于 ${CURRENT_DIR}/build"
ls -1 "${CURRENT_DIR}/build"/*.run 2>/dev/null || true
