"""Compare a device output dump against FP16 ReLU on the matching input."""
import argparse
from pathlib import Path
from math import prod

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("shape", type=int, nargs=4, metavar="DIM")
    args = parser.parse_args()
    if min(args.shape) < 0:
        parser.error("dimensions must be nonnegative")
    size = prod(args.shape) * 2
    for path in (args.input, args.output):
        if path.stat().st_size != size:
            parser.error(f"{path}: expected {size} bytes")
    x = np.fromfile(args.input, dtype="<f2").reshape(args.shape)
    y = np.fromfile(args.output, dtype="<f2").reshape(args.shape)
    if not np.isfinite(x).all():
        parser.error("use finite inputs for this comparison")
    np.testing.assert_array_equal(y, np.maximum(x, np.float16(0)))
    print(f"PASS: {x.size} FP16 elements")


if __name__ == "__main__":
    main()
