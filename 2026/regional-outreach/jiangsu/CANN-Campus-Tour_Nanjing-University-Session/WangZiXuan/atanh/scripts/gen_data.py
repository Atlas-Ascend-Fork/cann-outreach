#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 算子测试数据生成脚本。

生成 float16 输入 x（取值范围 (-0.9, 0.9)，保证 |x| < 1）
以及 numpy 计算的 float16 期望输出 golden。
用法:
    python3 gen_data.py [shape...] [output_dir]
默认: python3 gen_data.py 4 8 8 8 ./data
"""
import sys
import os
import numpy as np

SHAPE_DEFAULT = (4, 8, 8, 8)
OUT_DIR_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def main():
    args = sys.argv[1:]
    if all(a.isdigit() for a in args[:4]) and len(args) >= 4:
        shape = tuple(int(a) for a in args[:4])
        out_dir = args[4] if len(args) > 4 else OUT_DIR_DEFAULT
    else:
        shape = SHAPE_DEFAULT
        out_dir = args[0] if args else OUT_DIR_DEFAULT

    os.makedirs(out_dir, exist_ok=True)

    np.random.seed(0)
    # 输入取 (-0.9, 0.9)，保证定义域 |x| < 1
    x = np.random.uniform(-0.9, 0.9, shape).astype(np.float16)

    # 期望输出：float32 计算后转回 float16
    x_f32 = x.astype(np.float32)
    golden = (0.5 * np.log((1.0 + x_f32) / (1.0 - x_f32))).astype(np.float16)

    x_path = os.path.join(out_dir, "input_x.bin")
    golden_path = os.path.join(out_dir, "golden_y.bin")
    x.tofile(x_path)
    golden.tofile(golden_path)

    print("[gen_data] shape      =", shape)
    print("[gen_data] input  bin =", os.path.abspath(x_path))
    print("[gen_data] golden bin =", os.path.abspath(golden_path))


if __name__ == "__main__":
    main()
