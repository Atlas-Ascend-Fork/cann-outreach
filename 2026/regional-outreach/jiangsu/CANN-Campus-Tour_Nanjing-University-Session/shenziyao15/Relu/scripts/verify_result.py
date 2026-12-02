#!/usr/bin/env python3
# 校验 Relu 算子实际输出与期望结果（golden）是否一致
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Verify Relu operator result")
    parser.add_argument("--actual", type=str, required=True,
                        help="算子实际输出文件（float16 bin）")
    parser.add_argument("--golden", type=str, required=True,
                        help="期望输出文件（由 gen_data.py 生成）")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对误差容忍度")
    parser.add_argument("--atol", type=float, default=1e-5, help="绝对误差容忍度")
    args = parser.parse_args()

    if not os.path.isfile(args.actual):
        raise FileNotFoundError(f"actual file not found: {args.actual}")
    if not os.path.isfile(args.golden):
        raise FileNotFoundError(f"golden file not found: {args.golden}")

    actual = np.fromfile(args.actual, dtype=np.float16)
    golden = np.fromfile(args.golden, dtype=np.float16)

    if actual.size != golden.size:
        raise SystemExit(
            f"size mismatch: actual={actual.size}, golden={golden.size}")

    if np.allclose(actual, golden, rtol=args.rtol, atol=args.atol):
        print(f"PASS: all {actual.size} elements matched "
              f"(rtol={args.rtol}, atol={args.atol})")
    else:
        diff = np.abs(actual.astype(np.float32) - golden.astype(np.float32))
        bad = np.argwhere(diff > args.atol + args.rtol *
                          np.abs(golden.astype(np.float32))).flatten()
        print(f"FAIL: mismatch count={bad.size}, "
              f"first bad index={bad[:5]}, "
              f"max abs diff={diff.max():.6f}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
