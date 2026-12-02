#!/usr/bin/env bash
# =============================================================================
# add_custom 算子验证脚本
#
# 功能：
#   1. 检查 CANN 环境是否就绪
#   2. 编译 aclnn 验证程序 scripts/test_aclnn_add_custom.cpp
#   3. 运行验证程序，逐元素比对 z == x + y
#
# 用法：
#   ./scripts/run_test.sh [N2] [N1]
#   例： ./scripts/run_test.sh 4 512
#
# 前置条件：
#   - 已执行 ./build.sh，生成算子包（含 aclnn 接口头与库）
#   - 已加载 CANN 环境（CANN_HOME 已设置）
#
# 说明：
#   ACLNN_INC / OP_LIB 指向构建产物中的 aclnn 接口头目录与算子库目录，
#   具体路径随 CANN 版本与算子包（run 包）布局变化，请按实际包结构设置。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
BUILD_DIR="${PROJECT_DIR}/build"

N2="${1:-4}"
N1="${2:-512}"

# ---------- 定位 CANN / ascend-toolkit 目录 ----------
if [[ -z "${CANN_HOME:-}" ]]; then
    echo "[ERROR] 未检测到 CANN_HOME，请先 source set_env.sh" >&2
    exit 1
fi
ASCEND_HOME_A="${ASCEND_HOME_AIC:-${ASCEND_HOME_A:-${CANN_HOME}/ascend-toolkit/latest}}"
if [[ ! -d "${ASCEND_HOME_A}" ]]; then
    echo "[WARN] 无法定位 ascend-toolkit 目录：${ASCEND_HOME_A}" >&2
    echo "       请设置 ASCEND_HOME_AIC 或将 CANN_HOME 指向正确版本" >&2
fi

# ---------- 定位构建产物（aclnn 接口头目录 / 算子库目录） ----------
# run 包典型布局：${BUILD_DIR}/<vendor>/opp/{include,lib64,ops}
# 请按实际包结构调整下面两个变量。
ACLNN_INC=""    # TODO: aclnn_add_custom.h 所在目录（通常为包内 include 目录）
OP_LIB=""       # TODO: libcust_opapi.so / libcust_optiling.so 所在目录（包内 lib64）

if [[ -z "${ACLNN_INC}" && -d "${BUILD_DIR}" ]]; then
    # 自动探测：在 build 目录下查找 aclnn 头文件与算子库
    ACLNN_INC="$(find "${BUILD_DIR}" -name "aclnn_add_custom.h" -print -quit 2>/dev/null | xargs -r dirname 2>/dev/null || true)"
    OP_LIB="$(find "${BUILD_DIR}" -name "libcust_opapi.so" -print -quit 2>/dev/null | xargs -r dirname 2>/dev/null || true)"
fi
echo "[INFO] ACLNN_INC = ${ACLNN_INC:-<未找到，请手动设置>}"
echo "[INFO] OP_LIB    = ${OP_LIB:-<未找到，请手动设置>}"

TEST_BIN="${BUILD_DIR}/test_aclnn_add_custom"
mkdir -p "${BUILD_DIR}"

CXX="${CXX:-g++}"
CXXFLAGS="-std=c++17 -O2"
INCLUDES="-I${ASCEND_HOME_A}/include"
if [[ -n "${ACLNN_INC}" ]]; then
    INCLUDES="${INCLUDES} -I${ACLNN_INC}"
fi
LDLIBS="-L${ASCEND_HOME_A}/lib64 -lacl -lacl_rt"
if [[ -n "${OP_LIB}" ]]; then
    LDLIBS="${LDLIBS} -L${OP_LIB}"
fi

# ---------- 编译验证程序 ----------
echo "[INFO] 编译验证程序 -> ${TEST_BIN}"
${CXX} ${CXXFLAGS} ${INCLUDES} \
    "${SCRIPT_DIR}/test_aclnn_add_custom.cpp" -o "${TEST_BIN}" ${LDLIBS}

# ---------- 运行验证程序 ----------
echo "[INFO] 运行验证程序：N2=${N2} N1=${N1}"
export LD_LIBRARY_PATH="${OP_LIB}:${ASCEND_HOME_A}/lib64:${LD_LIBRARY_PATH:-}"
"${TEST_BIN}" "${N2}" "${N1}"
