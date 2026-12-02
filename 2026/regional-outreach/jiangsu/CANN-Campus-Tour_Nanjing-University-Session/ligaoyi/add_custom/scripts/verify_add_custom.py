#!/usr/bin/env python3
"""Verify the output of the AddCustom operator against z = x + y.

All tensors are raw little-endian float16 binary files.

Example:
    python3 scripts/verify_add_custom.py \
        --x ./test_data/x.bin --y ./test_data/y.bin \
        --z ./test_data/z.bin --shape 37 93
"""

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare an add_custom output binary with the CPU reference."
    )
    parser.add_argument("--x", type=Path, required=True, help="input x binary file")
    parser.add_argument("--y", type=Path, required=True, help="input y binary file")
    parser.add_argument("--z", type=Path, required=True, help="operator output binary file")
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        required=True,
        metavar=("N2", "N1"),
        help="2-D shape of the tensors",
    )
    parser.add_argument("--rtol", type=float, default=1e-3, help="relative tolerance")
    parser.add_argument("--atol", type=float, default=1e-3, help="absolute tolerance")
    return parser.parse_args()


def load_tensor(path: Path, shape: Tuple[int, int]) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")

    expected = shape[0] * shape[1]
    data = np.fromfile(path, dtype=np.float16)
    if data.size != expected:
        raise ValueError(
            f"{path}: expected {expected} float16 elements for shape {shape}, "
            f"got {data.size}"
        )
    return data.reshape(shape)


def main() -> None:
    args = parse_args()
    n2, n1 = args.shape
    if n2 <= 0 or n1 <= 0:
        raise ValueError(f"shape must be positive, got [{n2}, {n1}]")

    x = load_tensor(args.x, (n2, n1))
    y = load_tensor(args.y, (n2, n1))
    actual = load_tensor(args.z, (n2, n1))

    # Single-rounding float16 reference: widen, add, round back once.
    expected = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    exact = np.array_equal(actual, expected)
    close = np.isclose(
        actual.astype(np.float32),
        expected.astype(np.float32),
        rtol=args.rtol,
        atol=args.atol,
        equal_nan=True,
    )
    mismatch_count = int(np.count_nonzero(~close))
    diff = np.abs(
        actual.astype(np.float32).reshape(-1)
        - expected.astype(np.float32).reshape(-1)
    )
    max_abs_error = float(diff.max()) if diff.size else 0.0

    print(f"shape          : [{n2}, {n1}]")
    print(f"exact match    : {exact}")
    print(f"mismatches     : {mismatch_count} / {n2 * n1}")
    print(f"max abs error  : {max_abs_error:.6f}")
    print(f"tolerance      : rtol={args.rtol}, atol={args.atol}")

    if mismatch_count != 0:
        indices = np.argwhere(~close).reshape(-1)[:10].tolist()
        print(f"first mismatch indices (flattened): {indices}")
        raise SystemExit("[FAIL] add_custom output does not match z = x + y")
    print("[PASS] add_custom output matches z = x + y")


if __name__ == "__main__":
    main()
