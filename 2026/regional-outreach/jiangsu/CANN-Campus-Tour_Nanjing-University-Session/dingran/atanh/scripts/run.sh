#!/bin/bash
# ============================================================================
# atanh 算子端到端验证脚本
#
# 流程：检查算子包 -> 编译验证程序 -> 生成测试数据 -> 执行算子 -> 精度对比
#
# 用法：
#   bash run.sh [N4] [N3] [N2] [N1]
#     - 4 个参数为输入 shape [N4, N3, N2, N1]，缺省 2 3 4 5
#
# 前置条件：
#   - 算子包已安装：bash build.sh -i（生成 $ASCEND_HOME_PATH/opp/vendors/atanh）
#   - 可用 NPU（npu-smi info 可见设备）
#   - Python3 + numpy
# ============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "${SCRIPT_DIR}")"
BUILD_DIR="${BASE_DIR}/build"
VERIFY_DIR="${BUILD_DIR}/verify"
DATA_DIR="${BUILD_DIR}/data"

N4=${1:-2}
N3=${2:-3}
N2=${3:-4}
N1=${4:-5}
SHAPE="${N4},${N3},${N2},${N1}"

echo "============================================"
echo ">>> atanh 算子端到端验证"
echo "    shape = [${N4}, ${N3}, ${N2}, ${N1}]"
echo "============================================"

if [ -z "$ASCEND_HOME_PATH" ]; then
    export ASCEND_HOME_PATH=/usr/local/Ascend/cann
fi
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH}

# ---------- 1. 检查算子包是否已安装 ----------
if [ ! -f "${ASCEND_HOME_PATH}/opp/vendors/atanh/op_api/include/aclnn_atanh.h" ]; then
    echo "[ERROR] 未找到 ${ASCEND_HOME_PATH}/opp/vendors/atanh/op_api/include/aclnn_atanh.h"
    echo "[ERROR] 请先安装算子包：bash ${BASE_DIR}/build.sh -i"
    exit 1
fi

# ---------- 2. 编译验证程序 ----------
echo ""
echo ">>> 编译验证程序 (scripts/test_aclnn_atanh.cpp) ..."
mkdir -p "${VERIFY_DIR}"
cd "${VERIFY_DIR}"
cmake "${SCRIPT_DIR}" -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc)"

# ---------- 3. 生成测试数据 ----------
echo ""
echo ">>> 生成测试数据 ..."
mkdir -p "${DATA_DIR}"
python3 "${SCRIPT_DIR}/gen_data.py" --shape "${SHAPE}" --out-dir "${DATA_DIR}"

# ---------- 4. 执行算子 ----------
echo ""
echo ">>> 执行算子 ..."
"${VERIFY_DIR}/bin/test_aclnn_atanh" \
    "${DATA_DIR}/input.bin" "${DATA_DIR}/output.bin" ${N4} ${N3} ${N2} ${N1}

# ---------- 5. 精度对比 ----------
echo ""
echo ">>> 精度对比 ..."
python3 "${SCRIPT_DIR}/verify_result.py" --shape "${SHAPE}" --out-dir "${DATA_DIR}"

echo ""
echo "============================================"
echo ">>> 验证流程结束（数据文件位于 ${DATA_DIR}/）"
echo "============================================"
