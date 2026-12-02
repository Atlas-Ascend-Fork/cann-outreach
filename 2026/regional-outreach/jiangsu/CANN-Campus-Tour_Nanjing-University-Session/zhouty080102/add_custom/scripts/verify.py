#!/usr/bin/env python3
"""比对 add_custom 算子输出与 golden 数据，验证逐元素加法结果。"""

import argparse
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Verify add_custom result against golden data")
    parser.add_argument("--result", required=True, help="binary file of the operator output z")
    parser.add_argument("--golden", default="./data/golden.bin", help="binary file of golden z")
    parser.add_argument("--n2", type=int, default=4, help="first dimension of the 2-D tensor")
    parser.add_argument("--n1", type=int, default=256, help="second dimension of the 2-D tensor")
    parser.add_argument("--rtol", type=float, default=0.0, help="relative tolerance of np.allclose")
    parser.add_argument("--atol", type=float, default=0.0, help="absolute tolerance of np.allclose")
    return parser.parse_args()


def main():
    args = parse_args()
    shape = (args.n2, args.n1)
    expected_size = args.n2 * args.n1

    result_path = Path(args.result)
    golden_path = Path(args.golden)
    if not result_path.is_file():
        raise FileNotFoundError(result_path)
    if not golden_path.is_file():
        raise FileNotFoundError(golden_path)

    result = np.fromfile(result_path, dtype=np.float16)
    golden = np.fromfile(golden_path, dtype=np.float16)
    if result.size != expected_size or golden.size != expected_size:
        raise ValueError(
            f"size mismatch: result={result.size}, golden={golden.size}, expected={expected_size}"
        )

    result = result.reshape(shape).astype(np.float32)
    golden = golden.reshape(shape).astype(np.float32)

    diff = np.abs(result - golden)
    max_abs_error = float(diff.max())
    mismatch_count = int(np.count_nonzero(diff > 0))
    passed = bool(np.allclose(result, golden, rtol=args.rtol, atol=args.atol))

    print(f"shape            : {shape}")
    print(f"elements         : {expected_size}")
    print(f"max absolute error: {max_abs_error}")
    print(f"mismatched elements: {mismatch_count}")
    print(f"rtol / atol      : {args.rtol} / {args.atol}")
    print("VERIFY PASS" if passed else "VERIFY FAIL")

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
