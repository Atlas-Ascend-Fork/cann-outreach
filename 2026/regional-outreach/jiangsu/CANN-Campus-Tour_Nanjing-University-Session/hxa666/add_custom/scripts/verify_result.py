#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py — add_custom 算子结果校验脚本

将算子实际输出 output_z.bin 与期望结果 golden.bin 逐元素比对，
float16 场景下默认允许 atol=1e-2、rtol=1e-2 的误差。

用法：
    python3 verify_result.py --output ./data/output_z.bin --golden ./data/golden.bin
"""
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Verify add_custom operator result")
    parser.add_argument("--output", type=str, required=True,
                        help="path of the operator output binary (output_z.bin)")
    parser.add_argument("--golden", type=str, required=True,
                        help="path of the golden binary (golden.bin)")
    parser.add_argument("--atol", type=float, default=1e-2,
                        help="absolute tolerance (default: 1e-2)")
    parser.add_argument("--rtol", type=float, default=1e-2,
                        help="relative tolerance (default: 1e-2)")
    args = parser.parse_args()

    for p in (args.output, args.golden):
        if not os.path.isfile(p):
            raise FileNotFoundError("file not found: {}".format(p))

    output = np.fromfile(args.output, dtype=np.float16)
    golden = np.fromfile(args.golden, dtype=np.float16)

    if output.size != golden.size:
        print("[FAIL] size mismatch: output={}, golden={}".format(output.size, golden.size))
        raise SystemExit(1)

    if np.allclose(output, golden, rtol=args.rtol, atol=args.atol):
        print("[PASS] result matches golden output (atol={}, rtol={}).".format(args.atol, args.rtol))
    else:
        diff = np.abs(output.astype(np.float32) - golden.astype(np.float32))
        print("[FAIL] result differs from golden. max_diff={}".format(diff.max()))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
