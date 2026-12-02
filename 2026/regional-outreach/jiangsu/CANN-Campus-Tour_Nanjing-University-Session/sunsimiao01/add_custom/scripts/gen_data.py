#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: CANN-Open-Software-License-2.0
"""Generate float16 input/expected-output binaries for add_custom (on-device flow).

Usage:
    python3 gen_data.py --shape 8 2048 --out ./data
Writes x.bin, y.bin (float16, ND) and z_expected.bin = x + y.
"""
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Generate add_custom test data")
    parser.add_argument("--shape", type=int, nargs=2, default=[8, 2048], metavar=("N2", "N1"))
    parser.add_argument("--out", type=str, default="./data")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    shape = tuple(args.shape)
    x = rng.uniform(-1.0, 1.0, size=shape).astype(np.float16)
    y = rng.uniform(-1.0, 1.0, size=shape).astype(np.float16)
    z = (x + y).astype(np.float16)

    os.makedirs(args.out, exist_ok=True)
    x.tofile(os.path.join(args.out, "x.bin"))
    y.tofile(os.path.join(args.out, "y.bin"))
    z.tofile(os.path.join(args.out, "z_expected.bin"))
    print(f"Generated {shape} float16 data in '{args.out}': x.bin, y.bin, z_expected.bin")


if __name__ == "__main__":
    main()