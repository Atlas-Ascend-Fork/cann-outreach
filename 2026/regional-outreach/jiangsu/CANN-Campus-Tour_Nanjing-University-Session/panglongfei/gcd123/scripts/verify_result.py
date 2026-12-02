#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py — compare an operator output .bin against a golden .bin.

Two modes:

  1. Single pair:
        python3 verify_result.py <output.bin> <golden.bin>

  2. All generated cases (reads cases.json, expects <data_dir>/output_<name>.bin):
        python3 verify_result.py --all <data_dir>

Tolerances are tuned for a float16 GCD operator whose values are small
integers (exact in float16), so mismatches surface as hard failures:

    atol = 1e-4 , rtol = 1e-2
"""
import argparse
import json
import os
import sys

import numpy as np

ATOL = 1e-4
RTOL = 1e-2


def _compare(out_path, golden_path, label=""):
    out = np.fromfile(out_path, dtype=np.float16).astype(np.float32)
    golden = np.fromfile(golden_path, dtype=np.float16).astype(np.float32)

    if out.shape != golden.shape:
        print("[{}] SHAPE MISMATCH: out={} golden={}".format(
            label, out.shape, golden.shape))
        return False

    abs_diff = np.abs(out - golden)
    rel_diff = abs_diff / (np.abs(golden) + 1e-6)
    failing = (abs_diff > ATOL) & (rel_diff > RTOL)
    n_fail = int(np.sum(failing))
    n_total = golden.size

    if n_fail == 0:
        print("[{}] PASS  shape={}  max_abs={:.6e}  max_rel={:.6e}  ({}/{} ok)"
              .format(label, list(golden.shape), float(np.max(abs_diff)),
                      float(np.max(rel_diff)), n_total, n_total))
        return True

    print("[{}] FAIL  shape={}  max_abs={:.6e}  max_rel={:.6e}  "
          "mismatches={}/{}".format(label, list(golden.shape),
                                    float(np.max(abs_diff)),
                                    float(np.max(rel_diff)), n_fail, n_total))
    for idx in np.where(failing)[0][:5]:
        print("    [{}] out={} golden={} diff={:.6e}".format(
            int(idx), out[idx], golden[idx], abs_diff[idx]))
    return False


def main():
    parser = argparse.ArgumentParser(description="Verify gcd123 output vs golden.")
    parser.add_argument("paths", nargs="*", help="output.bin golden.bin (single mode)")
    parser.add_argument("--all", dest="data_dir", metavar="DATA_DIR",
                        help="verify every case found in DATA_DIR/cases.json")
    args = parser.parse_args()

    if args.data_dir:
        manifest_path = os.path.join(args.data_dir, "cases.json")
        if not os.path.isfile(manifest_path):
            print("cases.json not found in {}".format(args.data_dir))
            sys.exit(2)
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        all_ok = True
        for case in manifest["cases"]:
            name = case["name"]
            out_path = os.path.join(args.data_dir, "output_{}.bin".format(name))
            golden_path = os.path.join(args.data_dir, "golden_{}.bin".format(name))
            if not os.path.isfile(out_path):
                print("[{}] SKIP  (no output_{}.bin)".format(name, name))
                all_ok = False
                continue
            all_ok = _compare(out_path, golden_path, label=name) and all_ok
        print("\nOverall: {}".format("PASS" if all_ok else "FAIL"))
        sys.exit(0 if all_ok else 1)

    if len(args.paths) < 2:
        parser.print_help()
        sys.exit(2)

    ok = _compare(args.paths[0], args.paths[1], label="single")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
