#!/bin/bash
# ============================================================
# atanh 算子端到端验证脚本
# 流程：生成输入 -> 生成参考结果 -> （由测试框架调用算子生成 output_y.bin）
#       -> 对比验证
# 用法：
#   bash scripts/run_test.sh [output_dir] [N4,N3,N2,N1]
# 说明：
#   1. 脚本生成 input_x.bin 与 NumPy 参考结果 ref_y.bin；
#   2. 若 output_y.bin（算子实际输出）存在于 output_dir，则自动执行
#      逐元素精度对比并给出 PASS/FAIL；
#   3. 若不存在，则提示先通过 CANN 测试框架运行算子生成该文件。
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-./run_out}"
SHAPE="${2:-4,3,2,2}"

mkdir -p "${OUT_DIR}"

echo "[atanh] 1/3 生成输入数据 ..."
python3 "${SCRIPT_DIR}/gen_input_data.py" "${OUT_DIR}" --shape "${SHAPE}"

echo "[atanh] 2/3 生成 NumPy 参考结果 ref_y.bin ..."
python3 - "${OUT_DIR}/input_x.bin" "${OUT_DIR}/ref_y.bin" "${SHAPE}" <<'EOF'
import sys
import numpy as np
in_path, out_path, shape_s = sys.argv[1], sys.argv[2], sys.argv[3]
shape = tuple(int(d) for d in shape_s.split(","))
x = np.fromfile(in_path, dtype=np.float16).reshape(shape)
np.arctanh(x.astype(np.float32)).astype(np.float16).tofile(out_path)
print("ref result saved to %s" % out_path)
EOF

echo "[atanh] 3/3 检查算子输出 ..."
if [ -f "${OUT_DIR}/output_y.bin" ]; then
    python3 "${SCRIPT_DIR}/verify_result.py" \
        --input "${OUT_DIR}/input_x.bin" \
        --output "${OUT_DIR}/output_y.bin" \
        --shape "${SHAPE}"
else
    echo "[atanh] 未找到 ${OUT_DIR}/output_y.bin"
    echo "[atanh] 请使用 CANN 测试框架（msopst / 自定义 main）执行 atanh 算子，"
    echo "        将输出数据保存为 ${OUT_DIR}/output_y.bin 后重新运行本脚本完成对比。"
fi
