#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 add_custom 算子验证所需的输入二进制数据（float16, ND 格式）。
用法: python3 gen_data.py [N2] [N1]
输出: x.bin / y.bin（当前目录）
"""
import numpy as np
import sys

def main():
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 16

    x = np.random.uniform(-10.0, 10.0, (n2, n1)).astype(np.float16)
    y = np.random.uniform(-10.0, 10.0, (n2, n1)).astype(np.float16)

    x.tofile("x.bin")
    y.tofile("y.bin")
    print("generated x.bin / y.bin, shape = [%d, %d], dtype = float16" % (n2, n1))

if __name__ == "__main__":
    main()
