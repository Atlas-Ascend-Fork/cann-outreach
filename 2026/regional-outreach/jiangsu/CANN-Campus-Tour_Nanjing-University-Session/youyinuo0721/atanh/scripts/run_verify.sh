#!/bin/bash
# ============================================================================
# 一键验证脚本：生成输入数据 + 提示运行算子 + 校验输出精度
# 用法:  bash scripts/run_verify.sh [元素总数] [输入文件] [输出文件]
# 说明:  本脚本完成数据生成与精度校验；步骤 2（调用算子得到输出）需在
#        单算子调用环境（如模型推理框架或自定义调用程序）中执行，
#        并将输出写入指定文件后再次运行本脚本进行校验。
# ============================================================================
set -e

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LENGTH=${1:-4096}
INPUT=${2:-input.bin}
OUTPUT=${3:-output.bin}

cd "${ROOT_DIR}"

if [ ! -f "${INPUT}" ]; then
    echo "[INFO] 步骤 1/3: 生成输入数据 (${LENGTH} 个 float16 元素)"
    python3 scripts/gen_data.py --length "${LENGTH}" --output "${INPUT}"
else
    echo "[INFO] 步骤 1/3: 已存在输入数据 ${INPUT}，跳过生成"
fi

echo "[INFO] 步骤 2/3: 请调用 atanh 算子，将输入 ${INPUT} 的计算结果写入 ${OUTPUT}"
if [ ! -f "${OUTPUT}" ]; then
    echo "[WARN] 未找到算子输出文件 ${OUTPUT}，请在算子执行后重新运行本脚本完成校验。"
    exit 0
fi

echo "[INFO] 步骤 3/3: 校验输出精度"
python3 scripts/verify.py --input "${INPUT}" --output "${OUTPUT}"
