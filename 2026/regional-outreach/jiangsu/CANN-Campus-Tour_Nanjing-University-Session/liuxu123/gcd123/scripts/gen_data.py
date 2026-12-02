#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate float16 ND binary test data for gcd123.

For each case the script writes:
    self.bin     input self (float16, 4-D, row-major)
    other.bin    input other (float16, 4-D, row-major)
    golden.bin   expected output (float16, broadcast shape)
    shape_info.txt  human-readable shape description

Usage:
    python3 scripts/gen_data.py                         # all built-in cases
    python3 scripts/gen_data.py --case 1                # one built-in case
    python3 scripts/gen_data.py --self 1,3,4,1 --other 2,1,4,8 \
            --outdir ./my_case
"""
import argparse
import os
import sys

import numpy as np

from golden import broadcast_shape, golden

CASES = [
    ([4, 3, 2, 2], [4, 3, 2, 2], "same shape"),
    ([4, 3, 2, 2], [1, 1, 1, 1], "scalar broadcast on other"),
    ([1, 3, 4, 1], [2, 1, 4, 8], "broadcast on both sides"),
    ([1, 1, 1, 1], [2, 3, 4, 8], "scalar broadcast on self"),
    ([2, 1, 1, 8], [1, 3, 4, 1], "mixed broadcast"),
]


def gen_case(self_shape, other_shape, outdir, seed=42, value_max=200):
    rng = np.random.default_rng(seed)
    out_shape = broadcast_shape(self_shape, other_shape)

    # Integer values in the exactly representable float16 range, including 0.
    self_arr = rng.integers(0, value_max + 1, size=self_shape).astype(np.float16)
    other_arr = rng.integers(0, value_max + 1, size=other_shape).astype(np.float16)
    golden_arr = golden(self_arr, other_arr)

    os.makedirs(outdir, exist_ok=True)
    self_arr.tofile(os.path.join(outdir, "self.bin"))
    other_arr.tofile(os.path.join(outdir, "other.bin"))
    golden_arr.tofile(os.path.join(outdir, "golden.bin"))
    with open(os.path.join(outdir, "shape_info.txt"), "w", encoding="utf-8") as f:
        f.write("self_shape=%s\n" % list(self_shape))
        f.write("other_shape=%s\n" % list(other_shape))
        f.write("out_shape=%s\n" % out_shape)

    print("[gen] %s self=%s other=%s -> out=%s" %
          (outdir, list(self_shape), list(other_shape), out_shape))


def main():
    parser = argparse.ArgumentParser(description="gcd123 test data generator")
    parser.add_argument("--case", type=int, default=0,
                        help="built-in case id (1..N); 0 means all")
    parser.add_argument("--self", type=str, default=None,
                        help="self shape, e.g. 1,3,4,1")
    parser.add_argument("--other", type=str, default=None,
                        help="other shape, e.g. 2,1,4,8")
    parser.add_argument("--outdir", type=str, default="./test_data",
                        help="output directory (default: ./test_data)")
    args = parser.parse_args()

    if (args.self is None) != (args.other is None):
        print("ERROR: --self and --other must be given together")
        sys.exit(1)

    if args.self is not None:
        try:
            s = [int(x) for x in args.self.split(",")]
            o = [int(x) for x in args.other.split(",")]
        except ValueError:
            print("ERROR: shapes must be comma-separated integers")
            sys.exit(1)
        gen_case(s, o, args.outdir)
        return

    if args.case > 0:
        if args.case > len(CASES):
            print("ERROR: case %d not found" % args.case)
            sys.exit(1)
        s, o, _ = CASES[args.case - 1]
        gen_case(s, o, os.path.join(args.outdir, "case%d" % args.case))
        return

    for idx, (s, o, _desc) in enumerate(CASES):
        gen_case(s, o, os.path.join(args.outdir, "case%d" % (idx + 1)))


if __name__ == "__main__":
    main()
