#!/usr/bin/env bash
# ============================================================================
# build_and_test.sh —— 一键构建并验证 add_custom 算子
#
# 流程：
#  1. 调用 ../build.sh 编译算子包；
#  2. 将 .run 算子包部署/解压到本地 deploy 目录；
#  3. 定位部署后的 aclnn 头文件与库，设置运行时库路径；
#  4. 编译 scripts/test_add_custom.cpp（aclnn 单算子调用）；
#  5. 运行验证程序，比较 z 与参考实现 x + y。
#
# 用法：
#   bash scripts/build_and_test.sh [soc_series] [n2] [n1]
# 例如：
#   bash scripts/build_and_test.sh ascend910b 32 256
#
# 说明：本脚本中的 CANN 工具链路径、算子包部署路径与运行时链接库名可能与
#       你的环境略有差异，如有报错请按注释位置做相应调整。
# ============================================================================
set -e

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT_DIR}"

SOC="${1:-ascend910b}"
N2="${2:-4}"
N1="${3:-256}"

# CANN 工具链路径（用于头文件、库与运行时环境）
ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
if [ -f "${ASCEND_HOME_PATH}/bin/set_env.bash" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME_PATH}/bin/set_env.bash"
fi
export ASCEND_HOME_PATH
CANN_INCLUDE="${ASCEND_HOME_PATH}/include"
CANN_LIB="${ASCEND_HOME_PATH}/lib64"

# --- 1. 编译算子包 ----------------------------------------------------------
echo "[build_and_test] 编译算子包 (SOC=${SOC}) ..."
./build.sh -s "${SOC}"

# --- 2. 部署 / 解压 .run 算子包 --------------------------------------------
RUN_FILE="$(ls -t build/*.run 2>/dev/null | head -n 1)"
if [ -z "${RUN_FILE}" ]; then
    echo "[build_and_test] 错误：未找到 .run 算子包，请检查编译是否成功。"
    exit 1
fi
DEPLOY_DIR="${ROOT_DIR}/deploy"
rm -rf "${DEPLOY_DIR}"
mkdir -p "${DEPLOY_DIR}"
echo "[build_and_test] 部署算子包：${RUN_FILE} -> ${DEPLOY_DIR}"
# 优先使用 makeself 的 --target/--noexec 静默解压；失败则回退到 --prefix。
bash "${RUN_FILE}" --target "${DEPLOY_DIR}" --noexec 2>/dev/null \
    || bash "${RUN_FILE}" --prefix "${DEPLOY_DIR}"

# --- 3. 定位部署后的 aclnn 头文件与库 --------------------------------------
OP_API_DIR="$(find "${DEPLOY_DIR}" -type d -name op_api | head -n 1)"
if [ -z "${OP_API_DIR}" ]; then
    echo "[build_and_test] 错误：未在部署目录中找到 op_api 目录。"
    exit 1
fi
INCLUDE_DIR="${OP_API_DIR}/include"
LIB_DIR="${OP_API_DIR}/lib"
export LD_LIBRARY_PATH="${LIB_DIR}:${CANN_LIB}:${LD_LIBRARY_PATH:-}"
echo "[build_and_test] 算子包头文件: ${INCLUDE_DIR}"
echo "[build_and_test] 算子包库:     ${LIB_DIR}"

# --- 4. 编译验证程序 --------------------------------------------------------
# 说明：acl/acl.h 与 aclnn/aclnn_base.h 来自 CANN 工具链；aclnn_add_custom.h
#       与 libcust_opapi.so 来自算子包。CANN 运行时库名随版本可能不同，
#       如链接失败请按本机 set_env.bash 中的实际库名补充（如 -lascendcl / -lacl_rt）。
echo "[build_and_test] 编译验证程序 ..."
g++ -std=c++17 -O0 \
    -I"${CANN_INCLUDE}" \
    -I"${INCLUDE_DIR}" \
    scripts/test_add_custom.cpp \
    -L"${CANN_LIB}" -L"${LIB_DIR}" \
    -lcust_opapi -lascendcl -lrt \
    -o build/test_add_custom

# --- 5. 运行验证 ------------------------------------------------------------
echo "[build_and_test] 运行验证 (shape=${N2}x${N1}) ..."
./build/test_add_custom "${N2}" "${N1}"
