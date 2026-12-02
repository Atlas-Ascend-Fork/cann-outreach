#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py —— atanh 算子结果验证脚本

以 numpy 的 arctanh 作为参考，与算子实际输出（.npy）逐元素比较，
输出最大误差与是否通过（float16 精度下默认容差 1e-2）。

用法：
    python3 verify_result.py --input input_x.npy --output output_y.npy [--rtol 1e-2]
"""
import argparse

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="verify atanh operator result")
    parser.add_argument("--input", type=str, required=True,
                        help="input data file (.npy), float16")
    parser.add_argument("--output", type=str, required=True,
                        help="operator output file (.npy), float16")
    parser.add_argument("--rtol", type=float, default=1e-2,
                        help="max allowed absolute error, default 1e-2")
    args = parser.parse_args()

    x = np.load(args.input)
    y = np.load(args.output)

    if x.shape != y.shape:
        print(f"[FAIL] shape mismatch: input {x.shape} vs output {y.shape}")
        raise SystemExit(1)

    golden = np.arctanh(x.astype(np.float32)).astype(np.float16)
    diff = np.abs(y.astype(np.float32) - golden.astype(np.float32))
    max_diff = float(np.max(diff)) if diff.size else 0.0

    passed = bool(np.all(diff <= args.rtol))
    print(f"max abs diff : {max_diff}")
    print(f"tolerance    : {args.rtol}")
    print(f"[{'PASS' if passed else 'FAIL'}] atanh verify result")

    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
