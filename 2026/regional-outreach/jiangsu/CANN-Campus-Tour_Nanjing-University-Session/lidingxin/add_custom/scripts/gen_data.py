#!/usr/bin/env python3
# 生成 add_custom 算子测试数据: float16, shape [N2, N1], ND 格式
# 输出:
#   input_x.bin    输入 x
#   input_y.bin    输入 y
#   golden.bin     期望输出 z = x + y
# 用法: python3 gen_data.py [N2] [N1] [outdir]

import numpy as np
import os
import sys


def main():
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    outdir = sys.argv[3] if len(sys.argv) > 3 else "./input"
    os.makedirs(outdir, exist_ok=True)

    x = np.arange(n2 * n1, dtype=np.float16).reshape(n2, n1)          # x = [0, 1, 2, ...]
    y = np.full((n2, n1), 2 * n2 * n1, dtype=np.float16) - x          # y = [256, 255, ...]
    golden = (x + y).astype(np.float16)

    x.tofile(os.path.join(outdir, "input_x.bin"))
    y.tofile(os.path.join(outdir, "input_y.bin"))
    golden.tofile(os.path.join(outdir, "golden.bin"))

    print(f"shape: [{n2}, {n1}], dtype: float16, format: ND")
    print(f"generated: {outdir}/input_x.bin, input_y.bin, golden.bin")


if __name__ == "__main__":
    main()
