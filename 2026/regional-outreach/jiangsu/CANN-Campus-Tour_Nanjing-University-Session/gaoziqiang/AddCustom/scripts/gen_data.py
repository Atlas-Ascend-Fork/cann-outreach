#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子的输入数据 golden 输出 (z = x + y)"""
import numpy as np
import os

def main():
    np.random.seed(0)
    n1, n2 = 8, 2048  # shape [N1, N2]，默认 8*2048 = 16384，满足对齐约束
    x = np.random.uniform(-10, 10, (n1, n2)).astype(np.float16)
    y = np.random.uniform(-10, 10, (n1, n2)).astype(np.float16)
    z = x + y

    out_dir = os.path.dirname(os.path.abspath(__file__))
    for name, data in (("x", x), ("y", y), ("z", z)):
        data.tofile(os.path.join(out_dir, f"{name}_fp16.bin"))
    print(f"生成完成: shape=({n1},{n2}), dtype=float16")

if __name__ == "__main__":
    main()
