#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 算子测试数据生成脚本
生成输入数据 input/x.bin（float16，取值范围 (-0.99, 0.99)）
以及期望输出 golden/y.bin，供 test_atanh.py 对比验证。
用法：python3 gen_data.py [N4 N3 N2 N1]
"""
import os
import sys
import numpy as np

SHAPE = (4, 4, 4, 4)  # 默认 4 维 shape [N4, N3, N2, N1]
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def gen_data(shape):
    # 取值限制在 (-0.99, 0.99)，避免 atanh 溢出
    x = np.random.uniform(-0.99, 0.99, shape).astype(np.float16)
    golden = (0.5 * np.log((1.0 + x.astype(np.float32)) /
                           (1.0 - x.astype(np.float32)))).astype(np.float16)
    return x, golden


def main():
    global SHAPE
    if len(sys.argv) == 5:
        SHAPE = tuple(int(v) for v in sys.argv[1:5])
        if len(SHAPE) != 4:
            print("错误：需要 4 个维度参数，如：python3 gen_data.py 4 4 4 4")
            sys.exit(1)

    x, golden = gen_data(SHAPE)

    os.makedirs(os.path.join(OUT_DIR, "input"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "golden"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "output"), exist_ok=True)

    x.tofile(os.path.join(OUT_DIR, "input", "x.bin"))
    golden.tofile(os.path.join(OUT_DIR, "golden", "y.bin"))

    print("shape =", list(SHAPE))
    print("已生成：", os.path.join(OUT_DIR, "input", "x.bin"))
    print("已生成：", os.path.join(OUT_DIR, "golden", "y.bin"))


if __name__ == "__main__":
    main()
