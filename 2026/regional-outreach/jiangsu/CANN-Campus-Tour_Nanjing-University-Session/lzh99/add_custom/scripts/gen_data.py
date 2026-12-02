#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子的输入数据文件 x.bin / y.bin（float16，ND 格式）。

用法：python3 gen_data.py [N2] [N1]
默认形状为 [8, 128]。
"""
import numpy as np

N2 = int(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 8
N1 = int(__import__("sys").argv[2]) if len(__import__("sys").argv) > 2 else 128

if __name__ == "__main__":
    np.random.seed(0)
    x = np.random.uniform(-10, 10, (N2, N1)).astype(np.float16)
    y = np.random.uniform(-10, 10, (N2, N1)).astype(np.float16)
    x.tofile("x.bin")
    y.tofile("y.bin")
    print(f"generated x.bin / y.bin, shape = [{N2}, {N1}], dtype = float16")
