#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 atanh 算子的输入数据文件 (float16 二进制)。

用法:
    python3 gen_data.py [元素个数默认 4096] [输出目录默认 ./data]

生成:
    data/input_x.bin   输入数据 (-1, 1) 区间内随机数
"""
import os
import sys

import numpy as np


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "./data"
    os.makedirs(out_dir, exist_ok=True)

    # 在 (-0.99, 0.99) 内生成随机数，避开 |x| >= 1 的无定义区域
    np.random.seed(0)
    data = np.random.uniform(-0.99, 0.99, count).astype(np.float16)

    x_path = os.path.join(out_dir, "input_x.bin")
    data.tofile(x_path)

    print("input count : %d (float16)" % count)
    print("input file  : %s" % x_path)


if __name__ == "__main__":
    main()
