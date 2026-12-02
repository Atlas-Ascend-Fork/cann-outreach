#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 atanh 算子测试数据：
  - input_x.bin : float16 输入数据，4 维 Shape [N4, N3, N2, N1]
用法:
  python3 gen_data.py [N4 N3 N2 N1]
默认 Shape 为 [4, 8, 16, 16]。输出写入 ./data 目录。
"""
import os
import sys
import numpy as np

SHAPE_DEFAULT = [4, 8, 16, 16]


def gen_data(shape):
    rng = np.random.default_rng(42)
    # 在 (-0.9, 0.9) 区间取值，保证 atanh 输出为有限值
    x = rng.uniform(-0.9, 0.9, size=shape).astype(np.float16)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)
    x.tofile(os.path.join(out_dir, "input_x.bin"))
    print("Shape: %s, 数据已写入 %s" % (list(shape), out_dir))


if __name__ == "__main__":
    if len(sys.argv) == 5:
        shape = [int(v) for v in sys.argv[1:5]]
    else:
        shape = SHAPE_DEFAULT
    gen_data(shape)
