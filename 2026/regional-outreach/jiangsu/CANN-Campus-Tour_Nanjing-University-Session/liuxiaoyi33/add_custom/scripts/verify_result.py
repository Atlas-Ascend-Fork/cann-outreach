#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对比 add_custom 算子输出 z.bin 与期望结果 golden.bin 是否一致"""
import numpy as np
import sys

def read_data(file):
    data = np.fromfile(file, dtype=np.float16)
    data = data.reshape(16, 32)
    return data

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("用法: python verify_result.py <z.bin> <golden.bin>")
        sys.exit(1)
    z = read_data(sys.argv[1])
    golden = read_data(sys.argv[2])
    diff = np.abs(z.astype(np.float32) - golden.astype(np.float32))
    if diff.max() < 1e-3:
        print("测试通过: 算子输出与期望结果一致 (max diff = %f)" % diff.max())
        sys.exit(0)
    else:
        print("测试失败: 算子输出与期望结果不一致 (max diff = %f)" % diff.max())
        sys.exit(1)
