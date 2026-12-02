#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py — 校验 add_custom 算子的实际输出 z 是否等于 x + y

用法：
    python3 verify_result.py --data_dir ./output [--atol 1e-3]

data_dir 下应包含：
    x.npy, y.npy       : 输入数据（gen_data.py 生成）
    golden_z.npy       : 期望输出（gen_data.py 生成）
    z.npy              : 算子实际输出（NPU/仿真运行后回传保存）

退出码：0 表示通过，1 表示失败。
"""
import argparse
import os
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="verify add_custom output z = x + y")
    parser.add_argument("--data_dir", type=str, default="./output", help="directory containing npy files")
    parser.add_argument("--atol", type=float, default=1e-3, help="absolute tolerance (float16)")
    args = parser.parse_args()

    def load(name):
        path = os.path.join(args.data_dir, name)
        if not os.path.isfile(path):
            print("[verify] missing file: {}".format(path))
            sys.exit(1)
        return np.load(path)

    x = load("x.npy").astype(np.float32)
    y = load("y.npy").astype(np.float32)
    golden = load("golden_z.npy").astype(np.float32)
    z = load("z.npy").astype(np.float32)

    if z.shape != golden.shape:
        print("[verify] FAILED: shape mismatch, z = {}, golden = {}".format(z.shape, golden.shape))
        sys.exit(1)

    expected = (x + y).astype(np.float32)
    ok = np.allclose(z, golden, atol=args.atol) and np.allclose(z, expected, atol=args.atol)
    max_diff = float(np.max(np.abs(z - golden)))

    if ok:
        print("[verify] PASS: z == x + y (max diff = {:.6f})".format(max_diff))
        sys.exit(0)
    else:
        print("[verify] FAILED: z != x + y (max diff = {:.6f})".format(max_diff))
        sys.exit(1)


if __name__ == "__main__":
    main()
