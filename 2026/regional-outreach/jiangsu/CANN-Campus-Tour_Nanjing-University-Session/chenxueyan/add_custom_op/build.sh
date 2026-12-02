#!/bin/bash
# =========================================================
# add_custom 自定义算子构建入口
# 用法：bash build.sh
# 前置：已安装 CANN（ASCEND_HOME 已配置）
# =========================================================
set -e

ASCEND_OP_HOME=$(cd "$(dirname "$0")" && pwd)
. "${ASCEND_OP_HOME}/scripts/get_libpath.sh"

CANN_PATH=${ASCEND_HOME_PATH}
CCEC=${CANN_PATH}/tools/compiler/ccec_compiler/bin/ccec
OUT_DIR=${ASCEND_OP_HOME}/out
CUSTOM_HOME=${CANN_PATH}/opp/custom

echo "[INFO] ASCEND_OP_HOME = ${ASCEND_OP_HOME}"
echo "[INFO] CANN_PATH      = ${CANN_PATH}"

# ---------- 0. 清理 ----------
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

# ---------- 1. 编译 host 侧 tiling 目标文件（ccec host 模式） ----------
echo "===== [1/3] ccec 编译 tiling（host 模式） ====="
cd "${OUT_DIR}"
"${CCEC}" -DTILING --run_mode=host --save_tm_file=tiling_data.h \
    -I"${CANN_PATH}/include" -I"${CANN_PATH}/include/bestuppi" \
    -I"${ASCEND_OP_HOME}/op_host/include" \
    -o "${OUT_DIR}/add_custom_tiling.o" \
    "${ASCEND_OP_HOME}/op_host/src/add_custom_tiling.cpp"

# ---------- 2. 编译 kernel（ccec device 模式） ----------
echo "===== [2/3] ccec 编译 kernel（device 模式） ====="
"${CCEC}" --run_mode=device --save_tm_file=tiling_data.h \
    -I"${CANN_PATH}/include" -I"${CANN_PATH}/include/bestuppi" \
    -I"${ASCEND_OP_HOME}/op_kernel" -I"${ASCEND_OP_HOME}/op_host/include" \
    -o "${OUT_DIR}/add_custom.o" \
    "${ASCEND_OP_HOME}/op_kernel/add_custom.cc"

# ---------- 3. 编译 host 侧动态库（cmake） ----------
echo "===== [3/3] cmake 编译 host 侧动态库 ====="
cmake -S "${ASCEND_OP_HOME}" -B "${OUT_DIR}/host_build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_HOME_PATH="${CANN_PATH}" \
    -DTILING_O_PATH="${OUT_DIR}/add_custom_tiling.o"
cmake --build "${OUT_DIR}/host_build" --parallel

# ---------- 4. 拷贝产物至 opp/custom ----------
echo "===== 拷贝产物至 ${CUSTOM_HOME} ====="
mkdir -p "${CUSTOM_HOME}/op_host" "${CUSTOM_HOME}/op_kernel"
cp "${OUT_DIR}/host_build/libadd_custom_host.so" "${CUSTOM_HOME}/op_host/"
cp "${OUT_DIR}/add_custom.o" "${CUSTOM_HOME}/op_kernel/"

echo "[OK] 构建完成："
echo "     host so : ${CUSTOM_HOME}/op_host/libadd_custom_host.so"
echo "     kernel  : ${CUSTOM_HOME}/op_kernel/add_custom.o"
echo ""
echo "下一步验证："
echo "     export ASCEND_CUSTOM_OPP_PATH=${CUSTOM_HOME}"
echo "     python ${ASCEND_OP_HOME}/scripts/test_add_custom.py"
