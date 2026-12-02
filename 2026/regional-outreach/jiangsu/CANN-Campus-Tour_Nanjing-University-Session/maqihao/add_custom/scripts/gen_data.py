#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 add_custom 算子验证所需的输入数据与标杆结果：
  x.bin / y.bin   : float16 随机输入（shape 2 维 [N2, N1]，ND）
  golden.bin      : z = x + y 的标杆结果（float16）
用法: python3 gen_data.py [N2] [N1]   （默认 8 2048）
"""
import sys
import numpy as np

def main():
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    shape = (n2, n1)

    x = np.random.uniform(-10, 10, shape).astype(np.float16)
    y = np.random.uniform(-10, 10, shape).astype(np.float16)
    z = (x + y).astype(np.float16)

    x.tofile("x.bin")
    y.tofile("y.bin")
    z.tofile("golden.bin")
    print("generated: x.bin, y.bin, golden.bin, shape =", shape)

if __name__ == "__main__":
    main()
