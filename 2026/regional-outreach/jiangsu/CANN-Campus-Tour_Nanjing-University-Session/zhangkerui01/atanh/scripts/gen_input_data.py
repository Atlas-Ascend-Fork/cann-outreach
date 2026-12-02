#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 算子测试数据生成脚本

生成输入数据 input.bin（float16 二进制）与期望输出 golden.bin（float32 二进制），
供 atanh 算子运行验证使用。

用法：
    python3 gen_input_data.py [N4 N3 N2 N1] [output_dir]
默认形状：4 3 2 5（共 120 个元素）
"""

import os
import sys
import numpy as np


def gen_data(shape, out_dir):
    # 在 (-0.9, 0.9) 内取随机数，避开 |x| = 1 处 atanh 的奇点
    x = np.random.uniform(-0.9, 0.9, size=shape).astype(np.float16)

    # 以 float32 精度计算期望值
    x_f32 = x.astype(np.float32)
    golden = 0.5 * np.log((1.0 + x_f32) / (1.0 - x_f32)).astype(np.float32)

    os.makedirs(out_dir, exist_ok=True)
    in_path = os.path.join(out_dir, "input.bin")
    golden_path = os.path.join(out_dir, "golden.bin")
    x.tofile(in_path)
    golden.tofile(golden_path)

    print(f"shape           : {shape}")
    print(f"input  saved to : {in_path}")
    print(f"golden saved to : {golden_path}")


if __name__ == "__main__":
    shape = tuple(int(v) for v in sys.argv[1:5]) if len(sys.argv) >= 5 else (4, 3, 2, 5)
    if len(shape) != 4:
        print("ERROR: shape must be 4 dims, e.g. 4 3 2 5")
        sys.exit(1)
    out_dir = sys.argv[5] if len(sys.argv) >= 6 else os.path.join(os.path.dirname(__file__), "data")
    gen_data(shape, out_dir)
