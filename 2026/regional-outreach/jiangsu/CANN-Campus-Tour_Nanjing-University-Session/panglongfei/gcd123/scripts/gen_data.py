#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py — generate 4D broadcast test data and the numpy golden for gcd123.

For every test case the script writes (into the output directory, default
<project>/data):

    input_self_<name>.bin   self in its ORIGINAL (possibly smaller) shape
    input_other_<name>.bin  other in its ORIGINAL (possibly smaller) shape
    golden_<name>.bin       reference output over the broadcast shape
    cases.json              manifest (shapes / element counts per case)

The input .bin files are stored FLAT (row-major, last dimension fastest) in
float16 and contain the ORIGINAL input tensors — the operator performs the
broadcast internally. The golden is stored flat over the broadcast shape.

Values are drawn from a small integer pool so that:
  * float16 represents them exactly (no rounding ambiguity), and
  * the GCDs are meaningful and cover edge cases (0, 1, primes, multiples).

Usage:
    python3 gen_data.py [--out-dir DIR]
"""
import argparse
import json
import os

import numpy as np

from golden import compute_golden

# Small integer pool: exact in float16, yields interesting GCDs.
VALUE_POOL = np.array([0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96],
                      dtype=np.float16)

# (case name, self shape, other shape). other must be broadcast-compatible
# with self; the broadcast result is the output shape.
CASES = [
    ("same",      (2, 2, 3, 4),  (2, 2, 3, 4)),
    ("scalar",    (2, 2, 3, 4),  (1, 1, 1, 1)),
    ("dim",       (4, 1, 8, 16), (1, 3, 1, 1)),
    ("broadcast", (2, 1, 8, 16), (2, 3, 1, 1)),
    ("last",      (1, 1, 1, 8),  (2, 2, 3, 8)),
]


def _rand_values(shape, seed):
    rng = np.random.default_rng(seed)
    return rng.choice(VALUE_POOL, size=shape).astype(np.float16)


def _ensure_zeros(arr):
    """Force a couple of zero entries so gcd(0, x) / gcd(0, 0) are covered."""
    flat = arr.reshape(-1)
    if flat.size >= 2:
        flat[0] = np.float16(0.0)
        flat[1] = np.float16(0.0)
    return arr


def gen_case(name, self_shape, other_shape, out_dir, seed):
    self_arr = _rand_values(self_shape, seed)
    other_arr = _rand_values(other_shape, seed + 1000)
    self_arr = _ensure_zeros(self_arr)
    other_arr = _ensure_zeros(other_arr)

    bc_shape = np.broadcast(np.empty(self_shape), np.empty(other_shape)).shape
    self_bc = np.broadcast_to(self_arr, bc_shape)
    other_bc = np.broadcast_to(other_arr, bc_shape)
    golden = compute_golden(self_bc, other_bc)

    self_arr.reshape(-1).astype(np.float16).tofile(
        os.path.join(out_dir, "input_self_{}.bin".format(name)))
    other_arr.reshape(-1).astype(np.float16).tofile(
        os.path.join(out_dir, "input_other_{}.bin".format(name)))
    golden.reshape(-1).astype(np.float16).tofile(
        os.path.join(out_dir, "golden_{}.bin".format(name)))

    return {
        "name": name,
        "self_shape": list(self_shape),
        "other_shape": list(other_shape),
        "out_shape": list(bc_shape),
        "self_elements": int(np.prod(self_shape)),
        "other_elements": int(np.prod(other_shape)),
        "out_elements": int(np.prod(bc_shape)),
    }


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(here)
    parser = argparse.ArgumentParser(description="Generate gcd123 test data.")
    parser.add_argument("--out-dir", default=os.path.join(project_root, "data"),
                        help="directory to write the .bin files and cases.json")
    args = parser.parse_args()

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    manifest = []
    for i, (name, self_shape, other_shape) in enumerate(CASES):
        info = gen_case(name, self_shape, other_shape, out_dir, seed=42 + i * 7)
        manifest.append(info)
        print("case {:<10s} self={} other={} out={} ({} elems)".format(
            name, info["self_shape"], info["other_shape"],
            info["out_shape"], info["out_elements"]))

    with open(os.path.join(out_dir, "cases.json"), "w", encoding="utf-8") as f:
        json.dump({"dtype": "float16", "cases": manifest}, f, indent=2,
                  ensure_ascii=False)

    print("\nWrote {} cases to: {}".format(len(manifest), out_dir))


if __name__ == "__main__":
    main()
