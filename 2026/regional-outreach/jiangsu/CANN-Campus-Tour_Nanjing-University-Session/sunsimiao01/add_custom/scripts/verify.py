#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: CANN-Open-Software-License-2.0
"""Compare an add_custom output binary against the expected result.

Usage:
    python3 verify.py --shape 8 2048 --expected ./data/z_expected.bin --actual ./data/z.bin
"""
import argparse
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Verify add_custom output")
    parser.add_argument("--shape", type=int, nargs=2, default=[8, 2048], metavar=("N2", "N1"))
    parser.add_argument("--expected", type=str, required=True)
    parser.add_argument("--actual", type=str, required=True)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()

    shape = tuple(args.shape)
    expected = np.fromfile(args.expected, dtype=np.float16).reshape(shape)
    actual = np.fromfile(args.actual, dtype=np.float16).reshape(shape)

    ok = np.allclose(actual.astype(np.float32), expected.astype(np.float32),
                     rtol=args.rtol, atol=args.atol)
    if ok:
        print(f"PASS: {actual.size} elements match within rtol={args.rtol}, atol={args.atol}")
        return 0
    diff = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
    print(f"FAIL: max abs diff = {diff.max()}, mismatched = {int((diff > args.atol).sum())}")
    return 1


if __name__ == "__main__":
    sys.exit(main())