#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 atanh 算子测试输入数据 input_x.bin（float16，4 维 [4,3,2,1]）。

用法:
    python3 gen_data.py [输出目录，默认 ./data]
"""
import os
import sys

import numpy as np


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "./data"
    os.makedirs(out_dir, exist_ok=True)

    shape = [4, 3, 2, 1]
    # 取值限制在 (-1, 1) 内，避免 arctanh 发散；避开 0 便于比对
    x = np.random.uniform(-0.9, 0.9, shape).astype(np.float16)

    path = os.path.join(out_dir, "input_x.bin")
    x.tofile(path)
    print("shape:", shape)
    print("saved:", os.path.abspath(path))


if __name__ == "__main__":
    main()
