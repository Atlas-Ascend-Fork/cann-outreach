#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子测试输入数据 (x, y) 的二进制文件（float16, 小端）。"""
import sys
import numpy as np


def gen_data(shape, out_dir='.'):
    n2, n1 = shape
    x = np.random.uniform(-10, 10, (n2, n1)).astype(np.float16)
    y = np.random.uniform(-10, 10, (n2, n1)).astype(np.float16)
    x.tofile(f'{out_dir}/x.bin')
    y.tofile(f'{out_dir}/y.bin')
    np.save(f'{out_dir}/golden.npy', x + y)
    print(f'generated: shape={n2}x{n1}, dtype=float16')
    print(f'  {out_dir}/x.bin, {out_dir}/y.bin, golden.npy')


if __name__ == '__main__':
    # 用法: python gen_data.py [N2 N1 [out_dir]]
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    out_dir = sys.argv[3] if len(sys.argv) > 3 else '.'
    gen_data((n2, n1), out_dir)
