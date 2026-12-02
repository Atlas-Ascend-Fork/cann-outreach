#!/usr/bin/env bash
#
# add_custom 算子的端到端验证脚本：
#   编译并运行 scripts/aclnn_verify 下的 aclnn 单算子调用验证程序。
#
# 前置条件:
#   1. 已用根目录 build.sh 编译并安装算子包:
#        bash build.sh
#        ./build/custom_opp_*.run --install-path=<path>   # 默认 $HOME
#   2. 已 source 算子包环境变量（本脚本会自动尝试）:
#        source <install>/vendors/customize/bin/set_env.bash
#
# 用法:
#   bash scripts/run_verify.sh [CANN包路径] [算子包vendors/customize目录]
#   默认: CANN=/usr/local/Ascend/ascend-toolkit/latest, 算子包=$HOME/vendors/customize

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CANN_PKG_PATH="${1:-${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
CUSTOM_OPP_PATH="${2:-${CUSTOM_OPP_PATH:-${HOME}/vendors/customize}}"

echo "[verify] CANN 包路径 : ${CANN_PKG_PATH}"
echo "[verify] 算子包路径  : ${CUSTOM_OPP_PATH}"

# 加载 CANN 环境变量
if [ -f "${CANN_PKG_PATH}/set_env.sh" ]; then
    # shellcheck disable=SC1090
    source "${CANN_PKG_PATH}/set_env.sh"
fi
# 加载算子包环境变量（若存在）
if [ -f "${CUSTOM_OPP_PATH}/bin/set_env.bash" ]; then
    # shellcheck disable=SC1090
    source "${CUSTOM_OPP_PATH}/bin/set_env.bash"
fi

BUILD_DIR="${SCRIPT_DIR}/aclnn_verify/build"
mkdir -p "${BUILD_DIR}"

echo "[verify] 编译验证程序..."
cmake -S "${SCRIPT_DIR}/aclnn_verify" -B "${BUILD_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PKG_PATH}" \
    -DCUSTOM_OPP_PATH="${CUSTOM_OPP_PATH}"
cmake --build "${BUILD_DIR}" --parallel 8

echo "[verify] 运行验证程序..."
"${BUILD_DIR}/aclnn_add_custom_verify"
