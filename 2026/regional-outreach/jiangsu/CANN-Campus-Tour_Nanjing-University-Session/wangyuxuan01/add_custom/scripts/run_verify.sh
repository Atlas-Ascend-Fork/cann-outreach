#!/bin/bash
# ==============================================================================
# add_custom 一键验证脚本
# 流程: 构建算子 -> 生成测试数据 -> 编译并运行 ACL 执行程序 -> 校验结果
# 用法: bash run_verify.sh [SHAPE]   默认 shape 为 4,16
# ==============================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJ_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
DATA_DIR="${PROJ_DIR}/data"
SHAPE=${1:-"4,16"}

# 元素总数（按 2 维展开，第二维固定为 16）
NUMEL=$(python3 -c "import sys; s=[int(d) for d in '${SHAPE}'.split(',')]; print(s[0]*s[1])")

# 1. 构建算子
bash "${PROJ_DIR}/build.sh"

# 2. 生成测试数据
python3 "${SCRIPT_DIR}/gen_data.py" --shape "${SHAPE}" --out "${DATA_DIR}"

# 3. 编译执行程序（需已配置 CANN Toolkit 环境变量，如通过 set_env.sh source）
CANN_PATH=${CANN_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
g++ -o "${DATA_DIR}/add_custom_test" "${SCRIPT_DIR}/acl_execute_add.cpp" \
    -I"${CANN_PATH}/include" -I"${CANN_PATH}/include/acl" \
    -L"${CANN_PATH}/lib64" -lascendcl -ldl -Wl,-rpath,"${CANN_PATH}/lib64"

# 4. 执行算子
LD_LIBRARY_PATH="${PROJ_DIR}/build_out:${LD_LIBRARY_PATH}" \
    "${DATA_DIR}/add_custom_test" \
    "${DATA_DIR}/x.bin" "${DATA_DIR}/y.bin" "${DATA_DIR}/result.bin" "${NUMEL}"

# 5. 校验
python3 "${SCRIPT_DIR}/verify_result.py" \
    --golden "${DATA_DIR}/golden.bin" --result "${DATA_DIR}/result.bin"
