#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 add_custom 算子测试数据：
  - input_x.bin / input_y.bin : float16 输入张量
  - golden_z.bin              : numpy 计算的期望输出 z = x + y
用法: python3 gen_data.py [shape] [output_dir]
  默认 shape 为 (8, 2048)，即 [N2, N1] = [8, 2048]
"""
import sys
import os
import numpy as np


def main():
    shape = (8, 2048)
    if len(sys.argv) > 1:
        shape = tuple(int(d) for d in sys.argv[1].replace("[", "").replace("]", "").split(","))
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "."
    os.makedirs(out_dir, exist_ok=True)

    x = np.random.randn(*shape).astype(np.float16)
    y = np.random.randn(*shape).astype(np.float16)
    z = (x + y).astype(np.float16)

    x.tofile(os.path.join(out_dir, "input_x.bin"))
    y.tofile(os.path.join(out_dir, "input_y.bin"))
    z.tofile(os.path.join(out_dir, "golden_z.bin"))
    print("data generated in %s, shape=%s" % (out_dir, shape))


if __name__ == "__main__":
    main()
