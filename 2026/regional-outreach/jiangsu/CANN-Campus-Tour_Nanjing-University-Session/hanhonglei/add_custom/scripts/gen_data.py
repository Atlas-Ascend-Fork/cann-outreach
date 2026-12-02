#!/usr/bin/env python3
# ==============================================================================
# 生成 add_custom 算子的输入数据 x.bin / y.bin (float16)
# 用法: python3 gen_data.py [num1] [num2]
#   num1, num2 为二维 shape [N1, N2], 默认 8 8
# ==============================================================================

import sys
import numpy as np


def main():
    num1 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    num2 = int(sys.argv[2]) if len(sys.argv) > 2 else 8

    x = np.random.uniform(-100, 100, (num1, num2)).astype(np.float16)
    y = np.random.uniform(-100, 100, (num1, num2)).astype(np.float16)

    x.astype(np.float16).tofile("x.bin")
    y.astype(np.float16).tofile("y.bin")

    print("gen data done: shape = [{}, {}]".format(num1, num2))
    print("x.bin and y.bin generated in current directory")


if __name__ == "__main__":
    main()
