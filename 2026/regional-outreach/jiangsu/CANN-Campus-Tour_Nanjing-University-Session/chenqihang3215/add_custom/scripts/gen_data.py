#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子的测试输入与期望输出（float16，shape=[N2, N1]）。

用法：
    python3 gen_data.py [N2] [N1] [output_dir]

生成文件（float16 二进制，小端）：
    <output_dir>/input_x.bin
    <output_dir>/input_y.bin
    <output_dir>/expected_z.bin   # z = x + y
"""
import os
import struct
import sys
import numpy as np


def write_f16(path, arr):
    with open(path, "wb") as f:
        f.write(arr.astype(np.float16).tobytes())


def main():
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "./result"
    os.makedirs(out_dir, exist_ok=True)

    x = np.random.uniform(-10.0, 10.0, (n2, n1)).astype(np.float16)
    y = np.random.uniform(-10.0, 10.0, (n2, n1)).astype(np.float16)
    z = (x + y).astype(np.float16)

    write_f16(os.path.join(out_dir, "input_x.bin"), x)
    write_f16(os.path.join(out_dir, "input_y.bin"), y)
    write_f16(os.path.join(out_dir, "expected_z.bin"), z)

    print("shape = [%d, %d], dtype = float16" % (n2, n1))
    print("written:", out_dir)


if __name__ == "__main__":
    main()
