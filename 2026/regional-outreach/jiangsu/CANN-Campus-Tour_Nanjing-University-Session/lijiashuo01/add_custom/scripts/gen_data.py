#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py —— 生成 add_custom 算子的输入数据与金标结果
生成 x.bin / y.bin / golden.bin 到当前目录, 形状 [N2, N1], float16
用法: python gen_data.py [N2] [N1]
"""
import numpy as np
import sys

def gen(N2=8, N1=16):
    x = np.random.uniform(-10, 10, (N2, N1)).astype(np.float16)
    y = np.random.uniform(-10, 10, (N2, N1)).astype(np.float16)
    golden = (x + y).astype(np.float16)
    x.astype(np.float16).tofile("x.bin")
    y.astype(np.float16).tofile("y.bin")
    golden.tofile("golden.bin")
    print(f"[INFO] 生成数据完成: shape=({N2},{N1}), dtype=float16")
    print("[INFO] 输出: x.bin, y.bin, golden.bin")

if __name__ == "__main__":
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    gen(n2, n1)
