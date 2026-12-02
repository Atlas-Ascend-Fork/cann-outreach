#!/usr/bin/env python3
# 生成 add_custom 算子的输入数据：x.bin、y.bin（float16）
# 用法：python3 gen_data.py [N2] [N1]

import numpy as np
import sys


def main():
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    x = np.random.uniform(-10, 10, (n2, n1)).astype(np.float16)
    y = np.random.uniform(-10, 10, (n2, n1)).astype(np.float16)
    x.tofile("x.bin")
    y.tofile("y.bin")
    print("Generated x.bin, y.bin with shape [{}, {}]".format(n2, n1))


if __name__ == "__main__":
    main()
