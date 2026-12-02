#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 Relu 算子测试数据（float16，4 维 [N4, N3, N2, N1]，ND 格式）
用法: python gen_data_ver1c.py [N4 N3 N2 N1]
"""
import numpy as np
import os
import sys

def gen_data():
    # 默认 shape [4, 3, 2, 4]，可通过命令行参数覆盖
    shape = [4, 3, 2, 4]
    args = [int(a) for a in sys.argv[1:4]]
    if len(args) == 4:
        shape = args
    assert len(shape) == 4, "输入必须为 4 维 shape"

    x = np.random.uniform(-10, 10, shape).astype(np.float16)
    # golden 值: y = max(x, 0)
    golden = np.maximum(x, np.zeros_like(x)).astype(np.float16)

    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    x.tofile("input/input_x.bin")

    print("shape:", shape)
    print("生成 input/input_x.bin 完成")

if __name__ == "__main__":
    gen_data()
