#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子测试输入数据 x.bin / y.bin (float16, ND, [N2, N1])"""

import numpy as np
import sys


def gen_data(n2, n1, out_dir="input"):
    x = np.random.uniform(-10, 10, (n2, n1)).astype(np.float16)
    y = np.random.uniform(-10, 10, (n2, n1)).astype(np.float16)
    x.tofile(f"{out_dir}/x.bin")
    y.tofile(f"{out_dir}/y.bin")
    print(f"generated x.bin / y.bin, shape=({n2}, {n1}), dtype=float16")


if __name__ == "__main__":
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "input"
    gen_data(n2, n1, out_dir)
