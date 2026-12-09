#!/bin/bash
# atanh 算子结果校验脚本
# 对比算子输出 output.bin 与参考结果 golden.bin (float16)
# 用法: bash check_result.sh <output.bin路径> [golden.bin路径, 默认scripts/output/golden.bin]

set -e

OUTPUT_BIN="${1:?用法: bash check_result.sh <output.bin路径> [golden.bin路径]}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GOLDEN_BIN="${2:-${SCRIPT_DIR}/output/golden.bin}"

for f in "${OUTPUT_BIN}" "${GOLDEN_BIN}"; do
    if [ ! -f "${f}" ]; then
        echo "[ERROR] 文件不存在: ${f}"
        exit 1
    fi
done

# 自动探测可用的 Python 解释器（逐个验证可执行, 跳过无效占位符）
PY_BIN=""
for cand in py python python3; do
    if command -v "${cand}" >/dev/null 2>&1 && "${cand}" --version >/dev/null 2>&1; then
        PY_BIN="${cand}"
        break
    fi
done
if [ -z "${PY_BIN}" ]; then
    echo "[ERROR] 未找到可用的 Python 解释器, 请安装 Python 并配置环境变量"
    exit 1
fi

"${PY_BIN}" - "${OUTPUT_BIN}" "${GOLDEN_BIN}" <<'PYEOF'
import sys
import numpy as np

out = np.fromfile(sys.argv[1], dtype=np.float16)
golden = np.fromfile(sys.argv[2], dtype=np.float16)
if out.size != golden.size:
    print("[ERROR] 元素数不一致: output={} golden={}".format(out.size, golden.size))
    sys.exit(1)

diff = np.abs(out.astype(np.float32) - golden.astype(np.float32))
max_diff = float(diff.max())
# float16 精度容差
tol = 1e-2
if max_diff <= tol:
    print("[PASS] max_diff = {:.6f} (tol = {})".format(max_diff, tol))
else:
    print("[FAIL] max_diff = {:.6f} 超出容差 {}".format(max_diff, tol))
    sys.exit(1)
PYEOF
