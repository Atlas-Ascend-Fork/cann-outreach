#!/usr/bin/env python3
"""Compare dumped FP16 ND tensors against a CPU reference."""
import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n2", type=int)
    parser.add_argument("n1", type=int)
    for name in ("x", "y", "z"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    shape = (args.n2, args.n1)
    if min(shape) < 0:
        parser.error("shape dimensions must be nonnegative")

    def load(path):
        expected_bytes = args.n2 * args.n1 * 2
        if path.stat().st_size != expected_bytes:
            parser.error(f"{path}: expected {expected_bytes} bytes for {shape}")
        return np.fromfile(path, dtype="<f2").reshape(shape)

    x, y, z = map(load, (args.x, args.y, args.z))
    with np.errstate(over="ignore", invalid="ignore"):
        expected = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)
    equal = (z == expected) | (np.isnan(z) & np.isnan(expected))
    if not np.all(equal):
        index = tuple(np.argwhere(~equal)[0])
        parser.exit(1, f"{index}: got {z[index]}, expected {expected[index]}\n")
    print(f"PASS: {z.size} FP16 elements match")


if __name__ == "__main__":
    main()
