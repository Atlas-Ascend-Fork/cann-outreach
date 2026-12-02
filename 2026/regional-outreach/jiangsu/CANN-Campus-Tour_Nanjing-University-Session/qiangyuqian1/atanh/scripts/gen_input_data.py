#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 算子输入数据生成脚本
生成 float16 类型的输入二进制文件 input_x.bin，形状默认 [4, 3, 2, 2]（4 维 ND）。
用法：python3 gen_input_data.py [output_dir] [--shape N4,N3,N2,N1]
取值范围 (-1, 1)，避免 atanh 定义域外（|x| < 1）。
"""
import argparse
import os
import numpy as np

DEFAULT_SHAPE = (4, 3, 2, 2)


def main():
    parser = argparse.ArgumentParser(description="Generate atanh input data")
    parser.add_argument("output_dir", nargs="?", default=".",
                        help="输出目录，默认当前目录")
    parser.add_argument("--shape", default="4,3,2,2",
                        help="4 维形状 N4,N3,N2,N1")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    shape = tuple(int(d) for d in args.shape.split(","))
    if len(shape) != 4:
        raise ValueError("形状必须为 4 维 [N4, N3, N2, N1]")

    np.random.seed(args.seed)
    # 限定 (-0.98, 0.98)，保证在 atanh 定义域内
    data = np.random.uniform(-0.98, 0.98, size=shape).astype(np.float16)

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "input_x.bin")
    data.tofile(out_path)
    print("input shape: %s, dtype: float16, saved to %s" %
          (list(shape), out_path))


if __name__ == "__main__":
    main()
