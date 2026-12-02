#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子测试数据生成脚本
生成 input_x.bin / input_y.bin（float16, ND 二进制文件），
供单算子调用工具或验证脚本使用。
"""
import os
import sys
import numpy as np

SHAPE = [8, 2048]  # [N2, N1]，2 维
DATA_TYPE = np.float16


def gen_data(shape):
    x = np.random.uniform(-10, 10, size=shape).astype(DATA_TYPE)
    y = np.random.uniform(-10, 10, size=shape).astype(DATA_TYPE)
    z = x + y  # 期望结果，用于验证时参考
    return x, y, z


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "./data"
    os.makedirs(out_dir, exist_ok=True)

    x, y, z = gen_data(SHAPE)
    x.tofile(os.path.join(out_dir, "input_x.bin"))
    y.tofile(os.path.join(out_dir, "input_y.bin"))
    z.tofile(os.path.join(out_dir, "golden_z.bin"))

    print("data generated in %s, shape = %s, dtype = %s" % (out_dir, SHAPE, DATA_TYPE))


if __name__ == "__main__":
    main()
