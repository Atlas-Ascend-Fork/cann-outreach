#!/usr/bin/env bash
# =============================================================================
# 编译验证程序 scripts/test_inplacersqrt.cpp
#
# 依赖:
#   - 已执行 ./build.sh 生成算子包 (build/ 下, 含自动生成的 ACLNN 头文件与库)
#   - CANN 工具包 (ASCEND_HOME_PATH)
#
# 用法: bash scripts/build_test.sh
# 产物: build/inplacersqrt_test
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
TEST_SRC="${SCRIPT_DIR}/test_inplacersqrt.cpp"
TEST_BIN="${BUILD_DIR}/inplacersqrt_test"

: "${ASCEND_HOME_PATH:?请先设置 ASCEND_HOME_PATH (CANN 工具包路径)}"

# ---------- 1. 定位构建产物 ----------
if [[ ! -d "${BUILD_DIR}" ]]; then
    echo "[build_test] 错误: ${BUILD_DIR} 不存在, 请先执行 ./build.sh" >&2
    exit 1
fi

# 查找自动生成的 ACLNN 接口头文件 (名称以构建结果为准, 通常为 aclnn_inplacersqrt.h)
ACLNN_HDR="$(find "${BUILD_DIR}" -name 'aclnn_inplacersqrt*.h' -type f 2>/dev/null | head -n1 || true)"
if [[ -z "${ACLNN_HDR}" ]]; then
    echo "[build_test] 错误: 未找到生成的 ACLNN 头文件 (aclnn_inplacersqrt*.h)," >&2
    echo "              请先执行 ./build.sh 并确认算子包构建成功。" >&2
    exit 1
fi

# 算子包根目录: 头文件所在 include 目录的上一级
INCLUDE_DIR="$(dirname "${ACLNN_HDR}")"
OP_PKG_DIR="$(dirname "${INCLUDE_DIR}")"
echo "[build_test] ACLNN 头文件  : ${ACLNN_HDR}"
echo "[build_test] 算子包目录    : ${OP_PKG_DIR}"
echo "[build_test] CANN 工具包   : ${ASCEND_HOME_PATH}"

# ---------- 2. 编译 ----------
# 说明:
#   - include: CANN 公共头 + 算子包 include (生成的 ACLNN 接口);
#   - 链接:   算子包库 (cust_opapi/cust_optiling) + CANN 运行时 (laclop/lacl/lrt);
#   - 若你的 CANN 版本库名/目录略有差异, 按算子包实际产物微调下方 -L/-l。
g++ -std=c++17 -O2 -o "${TEST_BIN}" "${TEST_SRC}" \
    -I"${ASCEND_HOME_PATH}/include" \
    -I"${INCLUDE_DIR}" \
    -L"${OP_PKG_DIR}" \
    -L"${ASCEND_HOME_PATH}/lib64" \
    -Wl,-rpath,"${OP_PKG_DIR}" \
    -Wl,-rpath,"${ASCEND_HOME_PATH}/lib64" \
    -laclop -lacl -lrt

echo "[build_test] 编译完成: ${TEST_BIN}"
echo "[build_test] 运行验证: bash scripts/run_test.sh --no-rebuild  (或直接 ${TEST_BIN})"
