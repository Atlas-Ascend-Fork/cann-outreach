#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 Relu 算子测试输入数据
用法: python3 gen_data.py [N4] [N3] [N2] [N1]
默认形状 [16, 16, 16, 16], 生成 data/input_x.bin
"""
import os
import sys
import numpy as np

SHAPE_DEFAULT = [16, 16, 16, 16]


def main():
    shape = [int(v) for v in sys.argv[1:5]] if len(sys.argv) >= 5 else SHAPE_DEFAULT
    if len(shape) != 4:
        print("ERROR: need 4 dims, e.g. python3 gen_data.py 16 16 16 16")
        sys.exit(1)

    total = 1
    for d in shape:
        total *= d

    # 混合正负值, 覆盖正数、负数和 0
    rng = np.random.default_rng(2024)
    x = rng.standard_normal(total).astype(np.float16)
    x[0] = np.float16(0.0)
    x[1] = np.float16(-1.0)
    x[2] = np.float16(1.0)

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "input_x.bin")
    x.tofile(out_path)
    print("shape =", shape, " total =", total)
    print("saved:", os.path.abspath(out_path))


if __name__ == "__main__":
    main()
