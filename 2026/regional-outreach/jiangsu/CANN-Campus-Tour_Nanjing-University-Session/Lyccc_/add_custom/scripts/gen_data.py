#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 add_custom 算子的测试数据。

在 scripts 目录下运行:
    python3 gen_data.py [N2] [N1]

生成文件 (位于脚本同级 data 目录):
    data/input_x_{N2}x{N1}.bin     输入 x (float16)
    data/input_y_{N2}x{N1}.bin     输入 y (float16)
    data/golden_{N2}x{N1}.bin      期望输出 z = x + y (float16)
"""

import os
import sys
import numpy as np


def main():
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 16

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)

    x = np.random.randn(n2, n1).astype(np.float16)
    y = np.random.randn(n2, n1).astype(np.float16)
    z = (x + y).astype(np.float16)

    x_path = os.path.join(data_dir, "input_x_{}x{}.bin".format(n2, n1))
    y_path = os.path.join(data_dir, "input_y_{}x{}.bin".format(n2, n1))
    z_path = os.path.join(data_dir, "golden_{}x{}.bin".format(n2, n1))

    x.tofile(x_path)
    y.tofile(y_path)
    z.tofile(z_path)

    print("shape: [{}, {}]".format(n2, n1))
    print("generated:")
    print("  {}".format(x_path))
    print("  {}".format(y_path))
    print("  {}".format(z_path))


if __name__ == "__main__":
    main()
