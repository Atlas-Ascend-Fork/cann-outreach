#!/bin/bash
# 一键验证脚本：生成数据 -> 编译打包 -> 安装算子 -> （可选）运行 -> 校验结果
# 用法：bash scripts/run_add_custom.sh [SOC_VERSION] [N2] [N1]
# 前提：装有CANN toolkit的昇腾环境，python3 + numpy
# 说明：步骤4需要宿主侧调用程序（如CANN样例中的AclNNInvocation），
#       可通过环境变量 RUN_CMD 指定，例如：
#       RUN_CMD="./AclNNInvocation" bash scripts/run_add_custom.sh

set -e
PROJ_DIR=$(cd "$(dirname "$0")/.." && pwd)
SOC_VERSION=${1:-ascend910b}
N2=${2:-8}
N1=${3:-256}
RESULT_DIR=${PROJ_DIR}/scripts/result

echo "===== step 1: gen data ====="
python3 ${PROJ_DIR}/scripts/gen_data.py ${N2} ${N1} ${RESULT_DIR}

echo "===== step 2: build op package ====="
bash ${PROJ_DIR}/build.sh ${SOC_VERSION}

echo "===== step 3: install op package ====="
RUN_PKG=$(find ${PROJ_DIR}/build_out -name "add_custom_*.run" | head -n 1)
if [ -z "${RUN_PKG}" ]; then
    echo "op package not found"; exit 1
fi
bash ${RUN_PKG}

echo "===== step 4: run host invocation ====="
if [ -n "${RUN_CMD}" ]; then
    ${RUN_CMD}
else
    echo "[SKIP] RUN_CMD not set. Set it to a host-side invocation program"
    echo "       (e.g. CANN AclNNInvocation built against this op), which reads"
    echo "       ${RESULT_DIR}/input_x.bin, input_y.bin and writes output_z.bin."
fi

echo "===== step 5: verify result ====="
if [ -f ${RESULT_DIR}/output_z.bin ]; then
    python3 ${PROJ_DIR}/scripts/verify_result.py \
        ${RESULT_DIR}/output_z.bin ${RESULT_DIR}/expected_z.bin
    echo "===== verify done ====="
else
    echo "[SKIP] ${RESULT_DIR}/output_z.bin not found (host invocation was skipped)."
fi
