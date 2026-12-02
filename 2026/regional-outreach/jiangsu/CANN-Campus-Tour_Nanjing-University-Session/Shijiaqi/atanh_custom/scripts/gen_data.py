#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 atanh 算子的随机输入数据（float16, 4 维 ND）。

用法:
    python3 gen_data.py [--shape N4 N3 N2 N1] [--out input_x.bin]
"""
import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="gen atanh input data")
    parser.add_argument("--shape", type=int, nargs=4, default=[4, 8, 16, 16],
                        help="4-dim shape [N4 N3 N2 N1], default 4 8 16 16")
    parser.add_argument("--out", default="input_x.bin", help="output bin file")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    # 取值范围 (-0.95, 0.95)，避免 |x| 接近 1 时数值发散
    data = rng.uniform(-0.95, 0.95, size=args.shape).astype(np.float16)
    data.tofile(args.out)
    print("shape: {}".format(tuple(args.shape)))
    print("dtype: float16, elements: {}".format(data.size))
    print("saved to: {}".format(args.out))


if __name__ == "__main__":
    main()
