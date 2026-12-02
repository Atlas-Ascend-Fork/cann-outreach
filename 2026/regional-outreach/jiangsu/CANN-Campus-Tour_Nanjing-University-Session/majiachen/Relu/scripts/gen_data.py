#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 Relu 算子测试输入数据: input.bin (float16, 4维 [N4,N3,N2,N1])"""
import numpy as np
import os
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n4", type=int, default=2)
    parser.add_argument("--n3", type=int, default=4)
    parser.add_argument("--n2", type=int, default=8)
    parser.add_argument("--n1", type=int, default=16)
    parser.add_argument("--out", type=str, default="./data/input.bin")
    args = parser.parse_args()

    shape = [args.n4, args.n3, args.n2, args.n1]
    # 生成含正负值的 fp16 数据, 覆盖 relu 的两个分支
    x = (np.random.randn(*shape) * 2.0).astype(np.float16)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    x.tofile(args.out)
    np.save(args.out.replace(".bin", "_expected.npy"), np.maximum(x, np.float16(0)))
    print(f"shape={shape}, saved: {args.out}")


if __name__ == "__main__":
    main()
