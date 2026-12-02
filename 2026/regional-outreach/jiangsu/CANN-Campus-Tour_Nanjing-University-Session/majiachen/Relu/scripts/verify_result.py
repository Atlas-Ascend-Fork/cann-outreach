#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 Relu 算子输出: 对比 output.bin 与 numpy 期望结果"""
import numpy as np
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="./data/output.bin")
    parser.add_argument("--expected", type=str, default="./data/input_expected.npy")
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()

    got = np.fromfile(args.output, dtype=np.float16)
    exp = np.load(args.expected).flatten()

    if got.size != exp.size:
        print(f"[FAIL] size mismatch: got {got.size}, expected {exp.size}")
        return 1

    ok = np.allclose(got, exp, rtol=args.rtol, atol=args.atol)
    if ok:
        print(f"[PASS] all {exp.size} elements match.")
        return 0
    diff = np.abs(got - exp)
    print(f"[FAIL] max diff = {diff.max():.6f}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
