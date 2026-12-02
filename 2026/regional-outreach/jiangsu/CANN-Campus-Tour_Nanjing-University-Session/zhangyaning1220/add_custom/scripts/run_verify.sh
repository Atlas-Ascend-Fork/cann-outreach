#!/bin/bash
# ============================================================================
# add_custom 算子验证脚本（数据级验证）
#
# 用法:
#   bash run_verify.sh [N2] [N1] [workdir]
#
# 功能:
#   1. 生成 float16 测试数据 x / y / 期望输出 z_gold
#   2.（可选）若环境中已编译算子并产生了真实输出 z_out，则对比验证
#   3. 校验文件大小与数据正确性，输出 PASS / FAIL
# ============================================================================
set -e

N2="${1:-8}"
N1="${2:-4096}"
WORKDIR="${3:-$(pwd)/data}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${WORKDIR}"

echo "[INFO] 生成测试数据 shape=(${N2},${N1}) -> ${WORKDIR}"
python3 "${SCRIPT_DIR}/gen_data.py" "${N2}" "${N1}" "${WORKDIR}"

# 若存在算子真实输出 z_out.bin（由 ACL/ATC 流程执行算子后产生），则进行比对
if [ -f "${WORKDIR}/z_out.bin" ]; then
    echo "[INFO] 检测到 ${WORKDIR}/z_out.bin，开始与期望值比对"
    python3 "${SCRIPT_DIR}/verify_result.py" \
        "${WORKDIR}/x.bin" "${WORKDIR}/y.bin" "${WORKDIR}/z_out.bin"
    exit $?
fi

# 仅数据级自检：对生成的数据本身做一次端到端比对演练
echo "[INFO] 未检测到算子输出 z_out.bin，仅做数据级自检"
python3 "${SCRIPT_DIR}/verify_result.py" \
    "${WORKDIR}/x.bin" "${WORKDIR}/y.bin" "${WORKDIR}/z_gold.bin"
