#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare an operator output binary with the golden binary.

Usage:
    python3 scripts/verify_result.py --golden golden.bin --out out.bin
    python3 scripts/verify_result.py --dir ./test_data/case1 --out ./out.bin

Exit code 0 means every float16 element matches bit-for-bit; 1 means a
mismatch or a size error was found.
"""
import argparse
import os
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="gcd123 result verifier")
    parser.add_argument("--golden", type=str, default=None,
                        help="path to golden.bin")
    parser.add_argument("--out", type=str, required=True,
                        help="path to the operator output binary")
    parser.add_argument("--dir", type=str, default=None,
                        help="case directory containing golden.bin")
    args = parser.parse_args()

    golden_path = args.golden
    if golden_path is None:
        if args.dir is None:
            print("ERROR: provide --golden or --dir")
            sys.exit(1)
        golden_path = os.path.join(args.dir, "golden.bin")

    golden = np.fromfile(golden_path, dtype=np.float16)
    actual = np.fromfile(args.out, dtype=np.float16)

    if golden.size != actual.size:
        print("FAIL: element count mismatch: golden=%d actual=%d" %
              (golden.size, actual.size))
        sys.exit(1)

    g = golden.view(np.uint16)
    a = actual.view(np.uint16)
    bad = np.nonzero(g != a)[0]
    if bad.size == 0:
        print("PASS: %d float16 elements match" % golden.size)
        return

    print("FAIL: %d of %d elements differ" % (bad.size, golden.size))
    for i in bad[:10]:
        print("  index %d: expected %.6g, got %.6g" %
              (int(i), float(golden[i]), float(actual[i])))
    sys.exit(1)


if __name__ == "__main__":
    main()
