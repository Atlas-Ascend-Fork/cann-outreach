#!/bin/bash
# add_custom 算子端到端验证脚本：
# 1. 生成测试数据  2. 构建算子  3. 运行算子（可选）  4. 校验结果
# 用法: bash scripts/run_test.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"

N2=${N2:-4}
N1=${N1:-8}

echo "==> [1/3] 生成测试数据 shape=[${N2},${N1}] ..."
python3 "${SCRIPT_DIR}/gen_data.py" --n2 "${N2}" --n1 "${N1}" --out "${PROJECT_DIR}"

echo "==> [2/3] 构建算子 ..."
bash "${PROJECT_DIR}/build.sh"

echo "==> [3/3] 校验输出 ..."
# 若已在真实环境执行过算子并得到 z.bin，则执行校验：
if [ -f "${PROJECT_DIR}/z.bin" ]; then
    python3 "${SCRIPT_DIR}/verify_result.py" "${PROJECT_DIR}/z.bin" "${PROJECT_DIR}/golden.bin"
else
    echo "未检测到算子输出 z.bin，跳过结果比对。"
    echo "请在 Ascend 环境运行算子生成 z.bin 后，执行:"
    echo "  python3 scripts/verify_result.py z.bin golden.bin"
fi

echo "==> 测试脚本执行完毕"
