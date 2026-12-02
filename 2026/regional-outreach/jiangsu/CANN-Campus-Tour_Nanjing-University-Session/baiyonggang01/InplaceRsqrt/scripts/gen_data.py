#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 InplaceRsqrt 算子的输入数据文件 (float16 二进制)。"""
import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="InplaceRsqrt input data generator")
    parser.add_argument("--shape", type=int, nargs=4, default=[4, 3, 2, 2],
                        help="4 维 Shape [N4, N3, N2, N1]")
    parser.add_argument("--output", type=str, default="input_self.bin",
                        help="输出文件名")
    parser.add_argument("--seed", type=int, default=1234, help="随机种子")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    # float16 正数，避免 0 / 负数导致 sqrt 无意义
    data = (rng.uniform(0.01, 100.0, size=args.shape)).astype(np.float16)
    data.tofile(args.output)
    print("shape = %s, dtype = float16, file = %s" % (list(args.shape), args.output))


if __name__ == "__main__":
    main()
