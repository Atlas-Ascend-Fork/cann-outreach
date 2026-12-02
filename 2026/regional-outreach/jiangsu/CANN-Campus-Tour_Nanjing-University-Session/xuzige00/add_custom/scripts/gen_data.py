#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py
生成 add_custom 算子的测试输入数据 x、y（float16, ND, [N2, N1]），
并生成期望输出 golden（z = x + y），保存为 .bin 文件供测试脚本使用。
"""
import numpy as np
import os

N2 = 8   # shape 第 0 维
N1 = 16  # shape 第 1 维


def gen_data(out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    np.random.seed(42)

    x = np.random.uniform(-10.0, 10.0, size=(N2, N1)).astype(np.float16)
    y = np.random.uniform(-10.0, 10.0, size=(N2, N1)).astype(np.float16)
    golden = (x + y).astype(np.float16)

    x.tofile(os.path.join(out_dir, "x.bin"))
    y.tofile(os.path.join(out_dir, "y.bin"))
    golden.tofile(os.path.join(out_dir, "golden.bin"))
    print(f"[gen_data] shape=({N2},{N1}) dtype=float16")
    print(f"[gen_data] x.bin / y.bin / golden.bin written to {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    gen_data()
