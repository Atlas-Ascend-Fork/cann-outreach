#!/usr/bin/env bash
# add_custom 算子一键验证脚本：生成数据 -> 提示执行算子 -> 结果校验
# 用法: bash run_verify.sh [N2 N1]
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${PROJ_DIR}/build_out/data"
BUILD_OUT="${PROJ_DIR}/build_out"

N2=${1:-4}
N1=${2:-256}

# 1. 生成测试数据
python3 "${SCRIPT_DIR}/gen_data.py" --out "${DATA_DIR}" --shape "${N2}" "${N1}"

# 2. 执行算子（需在已完成编译并部署算子的昇腾环境中运行）
#    可通过自定义算子调用框架（如 acl 推理流程或 msopst）执行：
#    输入: ${DATA_DIR}/input_0.bin, ${DATA_DIR}/input_1.bin
#    输出写入: ${DATA_DIR}/output.bin
if [ ! -f "${DATA_DIR}/output.bin" ]; then
    echo "[WARN] ${DATA_DIR}/output.bin 不存在。"
    echo "       请先在昇腾环境中执行算子（见 README.md 验证方法），"
    echo "       将算子输出保存为 ${DATA_DIR}/output.bin 后重新运行本脚本。"
    exit 0
fi

# 3. 结果校验
python3 "${SCRIPT_DIR}/verify_result.py" \
    --output "${DATA_DIR}/output.bin" \
    --golden "${DATA_DIR}/golden.bin"
