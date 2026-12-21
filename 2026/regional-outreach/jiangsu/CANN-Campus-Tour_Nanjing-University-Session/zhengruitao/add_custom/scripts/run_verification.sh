#!/bin/bash
# add_custom 一键验证入口：构建 -> 安装算子包 -> 生成 golden -> aclnn 验证
# 注意：编译、安装与运行均需在装有 CANN toolkit 与昇腾硬件/仿真的环境执行。
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
BUILD_DIR="${ROOT_DIR}/build"

echo "==== [1/4] Build operator package ===="
"${ROOT_DIR}/build.sh"

echo "==== [2/4] Install operator package ===="
RUN_PKG="$(ls -1t "${BUILD_DIR}"/custom_opp_*.run 2>/dev/null | head -n 1 || true)"
if [ -z "${RUN_PKG}" ]; then
    echo "[ERROR] No custom_opp_*.run package found under ${BUILD_DIR}."
    exit 1
fi
echo "[INFO] Installing ${RUN_PKG} ..."
bash "${RUN_PKG}" --quiet || bash "${RUN_PKG}"

echo "==== [3/4] Generate golden data ===="
python3 "${SCRIPT_DIR}/gen_golden.py" --size 64 256 --outdir "${SCRIPT_DIR}/golden"

echo "==== [4/4] aclnn end-to-end verification ===="
export LD_LIBRARY_PATH="${ASCEND_OPP_PATH:-${ASCEND_TOOLKIT_HOME}/opp}/vendors/customize/op_api/lib:${LD_LIBRARY_PATH}"
python3 "${SCRIPT_DIR}/test_add_custom.py"

echo "[OK] add_custom verification pipeline finished."
echo "[INFO] Alternatively, compare a device run against:"
echo "       ${SCRIPT_DIR}/golden/{x.dat,y.dat,z_golden.dat} (msame / simulation)."
