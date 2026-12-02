#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
InplaceRsqrt - test data generator.

Produces (in the current working directory, or --out-dir):
  inplace_rsqrt_input.bin : FP16, 4-D shape [N4, N3, N2, N1], strictly positive
                            values (rsqrt is only defined for x > 0).
  inplace_rsqrt_ref.bin   : FP16 reference result 1/sqrt(x), computed in FP32
                            then cast to FP16 (the expected in-place output).
  inplace_rsqrt_meta.npy  : shape metadata consumed by verify_result.py.

Usage:
  python3 scripts/gen_test_data.py
  python3 scripts/gen_test_data.py --shape 4,8,16,32 --seed 7 --out-dir data
"""
import argparse
import os

import numpy as np


def parse_shape(text):
    parts = [int(p) for p in str(text).split(",")]
    if len(parts) != 4:
        raise ValueError("shape must be 4-D, e.g. 2,3,4,16 (got %r)" % text)
    if any(p <= 0 for p in parts):
        raise ValueError("all shape dims must be > 0")
    return tuple(parts)


def main():
    ap = argparse.ArgumentParser(description="Generate InplaceRsqrt test data.")
    ap.add_argument("--shape", default="2,3,4,16", help="4-D shape N4,N3,N2,N1")
    ap.add_argument("--seed", type=int, default=42, help="random seed")
    ap.add_argument("--lo", type=float, default=0.1, help="min input value (keep > 0)")
    ap.add_argument("--hi", type=float, default=4.0, help="max input value")
    ap.add_argument("--out-dir", default=".", help="output directory")
    args = ap.parse_args()

    if args.lo <= 0.0 or args.hi <= args.lo:
        raise ValueError("require 0 < lo < hi")

    shape = parse_shape(args.shape)
    os.makedirs(args.out_dir, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    # Strictly positive so 1/sqrt(x) is finite and defined.
    data = rng.uniform(args.lo, args.hi, size=np.prod(shape, dtype=np.int64)).astype(np.float16)
    data = data.reshape(shape)

    # Reference computed in FP32 for accuracy, then cast to FP16 (matches the
    # in-place output the kernel should produce).
    ref = (1.0 / np.sqrt(data.astype(np.float32))).astype(np.float16)

    in_path = os.path.join(args.out_dir, "inplace_rsqrt_input.bin")
    ref_path = os.path.join(args.out_dir, "inplace_rsqrt_ref.bin")
    meta_path = os.path.join(args.out_dir, "inplace_rsqrt_meta.npy")

    data.tofile(in_path)
    ref.tofile(ref_path)
    np.save(meta_path, np.array(shape, dtype=np.int64))

    print("wrote %-28s shape=%s dtype=float16" % (in_path, shape))
    print("wrote %s" % ref_path)
    print("wrote %s" % meta_path)


if __name__ == "__main__":
    main()
