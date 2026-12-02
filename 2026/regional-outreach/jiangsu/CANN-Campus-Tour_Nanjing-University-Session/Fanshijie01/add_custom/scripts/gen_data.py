#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子的测试数据（x、y 二值文件，float16，形状 [N2, N1]）"""
import numpy as np
import os

N2, N1 = 8, 4096          # 两维形状
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    x = np.random.randn(N2, N1).astype(np.float16)
    y = np.random.randn(N2, N1).astype(np.float16)
    z = x + y
    x.tofile(os.path.join(OUT_DIR, "x.bin"))
    y.tofile(os.path.join(OUT_DIR, "y.bin"))
    z.tofile(os.path.join(OUT_DIR, "z_golden.bin"))
    print(f"data generated in {OUT_DIR}: shape=({N2},{N1}), dtype=float16")

if __name__ == "__main__":
    main()
