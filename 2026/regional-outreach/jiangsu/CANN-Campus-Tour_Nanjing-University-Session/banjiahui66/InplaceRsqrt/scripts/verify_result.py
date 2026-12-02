#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
InplaceRsqrt - result verifier.

Compares the device-produced in-place output against the FP16 reference
(1/sqrt(x)) and reports max absolute / relative error. Passes when the max
relative error is within the FP16 tolerance for the rsqrt instruction.

Usage:
  python3 scripts/verify_result.py --output inplace_rsqrt_output.bin
  python3 scripts/verify_result.py --output out.bin --meta inplace_rsqrt_meta.npy
                                  --ref inplace_rsqrt_ref.bin --rel-tol 1e-2
"""
import argparse
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser(description="Verify InplaceRsqrt output.")
    ap.add_argument("--output", default="inplace_rsqrt_output.bin",
                    help="device output (the in-place overwritten tensor)")
    ap.add_argument("--ref", default="inplace_rsqrt_ref.bin",
                    help="reference 1/sqrt(x) in FP16")
    ap.add_argument("--meta", default="inplace_rsqrt_meta.npy",
                    help="shape metadata .npy")
    ap.add_argument("--rel-tol", type=float, default=1e-2,
                    help="max allowed relative error (FP16 default 1e-2)")
    args = ap.parse_args()

    for p in (args.output, args.ref, args.meta):
        if not os.path.exists(p):
            print("MISSING FILE: %s" % p)
            sys.exit(2)

    shape = tuple(np.load(args.meta).tolist())
    n = int(np.prod(shape))

    out = np.fromfile(args.output, dtype=np.float16).reshape(shape)
    ref = np.fromfile(args.ref, dtype=np.float16).reshape(shape)

    if out.size != n or ref.size != n:
        print("size mismatch: out=%d ref=%d expected=%d" % (out.size, ref.size, n))
        sys.exit(2)

    # Compare in FP32 to avoid FP16 underflow in the error computation.
    out32 = out.astype(np.float32)
    ref32 = ref.astype(np.float32)

    diff = np.abs(out32 - ref32)
    max_abs = float(diff.max()) if diff.size else 0.0

    # Relative error guarded against division by zero.
    denom = np.maximum(np.abs(ref32), 1e-6)
    rel = diff / denom
    max_rel = float(rel.max()) if rel.size else 0.0

    print("shape          : %s" % (shape,))
    print("max_abs_error  : %.6f" % max_abs)
    print("max_rel_error  : %.6f" % max_rel)
    print("rel_tol        : %.3e" % args.rel_tol)

    if max_rel <= args.rel_tol:
        print("RESULT: PASS")
        sys.exit(0)
    else:
        print("RESULT: FAIL (max_rel_error %.3e > %.3e)" % (max_rel, args.rel_tol))
        sys.exit(1)


if __name__ == "__main__":
    main()
