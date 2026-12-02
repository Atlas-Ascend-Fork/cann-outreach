#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子结果验证脚本

用法：
    python3 verify_result.py --output ./output/z.bin --golden ./data/golden.bin [--rtol 1e-3]

比较算子输出 z 与本地生成的 golden 数据，逐元素误差满足要求即通过。
"""

import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="verify add_custom result")
    parser.add_argument("--output", type=str, default="./output/z.bin",
                        help="算子输出文件（float16 二进制），默认 ./output/z.bin")
    parser.add_argument("--golden", type=str, default="./data/golden.bin",
                        help="golden 数据文件（float16 二进制），默认 ./data/golden.bin")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对误差容限，默认 1e-3")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差容限，默认 1e-3")
    args = parser.parse_args()

    if not os.path.isfile(args.output):
        print("[FAIL] 未找到算子输出文件：%s" % args.output)
        raise SystemExit(1)
    if not os.path.isfile(args.golden):
        print("[FAIL] 未找到 golden 数据文件：%s" % args.golden)
        raise SystemExit(1)

    out = np.fromfile(args.output, dtype=np.float16)
    golden = np.fromfile(args.golden, dtype=np.float16)

    if out.size != golden.size:
        print("[FAIL] 数据长度不一致：output = %d, golden = %d" % (out.size, golden.size))
        raise SystemExit(1)

    if np.allclose(out.astype(np.float32), golden.astype(np.float32),
                   rtol=args.rtol, atol=args.atol):
        max_err = np.max(np.abs(out.astype(np.float32) - golden.astype(np.float32)))
        print("[PASS] add_custom 验证通过，共 %d 个元素，最大绝对误差 %.6g" % (out.size, max_err))
    else:
        err = np.abs(out.astype(np.float32) - golden.astype(np.float32))
        print("[FAIL] add_custom 验证不通过，最大绝对误差 %.6g" % np.max(err))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
