#!/usr/bin/env python3
"""Generate float16 test data for the AddCustom operator.

The files are raw little-endian float16 binary files, which can be copied
directly to the device by an ACLNN/GE invocation program.

Example:
    python3 scripts/gen_data.py --shape 37 93 --out-dir ./test_data
"""

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate x/y/z_ref binary data for add_custom (z = x + y)."
    )
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        default=[32, 64],
        metavar=("N2", "N1"),
        help="2-D shape of x and y, default: 32 64",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("test_data"),
        help="output directory, default: ./test_data",
    )
    parser.add_argument("--seed", type=int, default=2026, help="random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    n2, n1 = args.shape
    if n2 <= 0 or n1 <= 0:
        raise ValueError(f"shape must be positive, got [{n2}, {n1}]")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(args.seed)
    # Keep inputs in a small range so float16 arithmetic is well conditioned.
    x = rng.uniform(-8.0, 8.0, size=(n2, n1)).astype(np.float16)
    y = rng.uniform(-8.0, 8.0, size=(n2, n1)).astype(np.float16)

    # The reference performs one float32 addition and one final round-to-half,
    # matching the ideal single-rounding behaviour of the device operation.
    z_ref = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    x.tofile(out_dir / "x.bin")
    y.tofile(out_dir / "y.bin")
    z_ref.tofile(out_dir / "z_ref.bin")

    meta = {
        "operator": "add_custom",
        "formula": "z = x + y",
        "shape": [n2, n1],
        "dtype": "float16",
        "byte_order": "little",
        "num_elements": int(n2 * n1),
        "seed": args.seed,
        "files": {
            "x": "x.bin",
            "y": "y.bin",
            "z_ref": "z_ref.bin",
        },
    }
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"generated test data in: {out_dir.resolve()}")
    print(f"  shape      : [{n2}, {n1}]")
    print(f"  elements   : {n2 * n1}")
    print("  x.bin      : input x")
    print("  y.bin      : input y")
    print("  z_ref.bin  : reference output z = x + y")
    print("Run the operator and save its output as z.bin, then run:")
    print(
        "  python3 scripts/verify_add_custom.py "
        f"--x {out_dir / 'x.bin'} --y {out_dir / 'y.bin'} "
        f"--z {out_dir / 'z.bin'} --shape {n2} {n1}"
    )


if __name__ == "__main__":
    main()
