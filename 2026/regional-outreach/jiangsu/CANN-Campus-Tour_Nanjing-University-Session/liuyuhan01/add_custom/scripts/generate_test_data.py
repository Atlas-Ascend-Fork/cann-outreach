#!/usr/bin/env python3
"""Generate test data (.npz) for the add_custom operator verification.

Produces x, y (random FP16 tensors) and the FP16 reference z = x + y, so that
the C++ verification program can compare the operator output against it.

Usage:
    python3 generate_test_data.py [--shape "4,2048"] [--out-dir data]

Requirements:
    pip install numpy
"""
import argparse
import os

import numpy as np


def parse_shape(value: str):
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError('shape must be 2-D, e.g. "4,2048"')
    return (int(parts[0]), int(parts[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=parse_shape, default=(4, 2048),
                        help='2-D shape "N2,N1" (default: 4,2048)')
    parser.add_argument("--out-dir", default="data", help="output directory (default: data)")
    parser.add_argument("--seed", type=int, default=11, help="random seed (default: 11)")
    args = parser.parse_args()

    n2, n1 = args.shape
    total = n2 * n1
    # The kernel launches 8 blocks with 8 tiles each; the element count must be
    # divisible by NUM_BLOCKS * TILE_NUM.
    if total % (8 * 8) != 0:
        raise SystemExit(
            f"shape {args.shape} has {total} elements; must be divisible by 64 "
            f"(NUM_BLOCKS * TILE_NUM). Try e.g. --shape 4,2048")

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    x = rng.standard_normal(size=(n2, n1), dtype=np.float32).astype(np.float16)
    y = rng.standard_normal(size=(n2, n1), dtype=np.float32).astype(np.float16)
    z_ref = (x + y).astype(np.float16)

    out_path = os.path.join(args.out_dir, f"add_custom_test_{n2}_{n1}.npz")
    np.savez(out_path, x=x, y=y, z_ref=z_ref)
    print(f"[generate_test_data] saved {out_path}")
    print(f"[generate_test_data] shape={list(args.shape)} dtype={x.dtype} "
          f"total elements={total}")
    print(f"[generate_test_data] value range: x in [{x.min():.3f}, {x.max():.3f}], "
          f"y in [{y.min():.3f}, {y.max():.3f}]")


if __name__ == "__main__":
    main()
