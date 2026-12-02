#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子的输入数据文件 (float16 二进制)"""
import numpy as np
import os

def main():
    n2, n1 = 8, 128  # 默认 shape [8, 128]，可按需修改
    x = np.random.uniform(-10, 10, (n2, n1)).astype(np.float16)
    y = np.random.uniform(-10, 10, (n2, n1)).astype(np.float16)
    z = x + y

    out_dir = os.path.dirname(os.path.abspath(__file__))
    x.tofile(os.path.join(out_dir, "x.bin"))
    y.tofile(os.path.join(out_dir, "y.bin"))
    z.tofile(os.path.join(out_dir, "golden.bin"))
    print(f"Generated data files in {out_dir}: x.bin, y.bin, golden.bin (shape [{n2}, {n1}], float16)")

if __name__ == "__main__":
    main()
