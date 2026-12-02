#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 add_custom 算子的测试输入数据 x、y（float16），并保存为 .bin 文件。
用法: python3 gen_data.py [shape] [output_dir]
"""
import sys
import numpy as np


def main():
    shape = (8, 8192)  # 默认 2 维 shape [N2, N1]
    if len(sys.argv) > 1:
        parts = sys.argv[1].strip("[]").replace(",", " ").split()
        shape = tuple(int(p) for p in parts)
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data"
    import os
    os.makedirs(out_dir, exist_ok=True)

    x = np.random.uniform(-100, 100, shape).astype(np.float16)
    y = np.random.uniform(-100, 100, shape).astype(np.float16)
    x.tofile(f"{out_dir}/x.bin")
    y.tofile(f"{out_dir}/y.bin")
    print(f"shape={shape}, 已生成 {out_dir}/x.bin 和 {out_dir}/y.bin")


if __name__ == "__main__":
    main()
