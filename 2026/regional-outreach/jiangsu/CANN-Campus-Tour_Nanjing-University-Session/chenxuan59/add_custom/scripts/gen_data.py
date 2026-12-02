#!/usr/bin/env python3
"""Generate reproducible float16 test data for the add_custom operator.

Outputs (default directory: ./data):
    x.bin       input x, row-major float16
    y.bin       input y, row-major float16
    golden.bin  reference z = x + y, row-major float16
    meta.json   shape / dtype / tolerance metadata used by verify_result.py

The files contain raw little-endian float16 data with no header, which is the
usual format for an ACLNN/aclnn single-operator test program.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np


def parse_shape(values: List[int]) -> Tuple[int, int]:
    if len(values) != 2:
        raise ValueError("shape must contain exactly two dimensions: N2 N1")
    n2, n1 = int(values[0]), int(values[1])
    if n2 <= 0 or n1 <= 0:
        raise ValueError("both dimensions must be positive")
    return n2, n1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate x/y/golden float16 data for add_custom.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        metavar=("N2", "N1"),
        default=(8, 2048),
        help="2-D shape of x and y",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="directory in which the .bin and .json files are written",
    )
    parser.add_argument("--seed", type=int, default=2026, help="NumPy random seed")
    parser.add_argument(
        "--value-range",
        type=float,
        default=10.0,
        help="x and y are sampled uniformly from [-value-range, value-range)",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-3,
        help="relative tolerance stored in meta.json",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-3,
        help="absolute tolerance stored in meta.json",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        shape = parse_shape(list(args.shape))
    except ValueError as exc:
        parser.error(str(exc))

    if args.value_range <= 0.0:
        parser.error("--value-range must be positive")
    if args.rtol < 0.0 or args.atol < 0.0:
        parser.error("--rtol and --atol must be non-negative")

    rng = np.random.default_rng(args.seed)
    x = rng.uniform(-args.value_range, args.value_range, size=shape).astype(np.float16)
    y = rng.uniform(-args.value_range, args.value_range, size=shape).astype(np.float16)
    # The operator performs float16 element-wise addition; keep the reference
    # in the same precision so the comparison is meaningful.
    golden = (x + y).astype(np.float16, copy=False)

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    files = {
        "x": "x.bin",
        "y": "y.bin",
        "golden": "golden.bin",
    }
    # Explicit little-endian storage makes the files portable.
    x.astype("<f2", copy=False).tofile(output_dir / files["x"])
    y.astype("<f2", copy=False).tofile(output_dir / files["y"])
    golden.astype("<f2", copy=False).tofile(output_dir / files["golden"])

    meta = {
        "operator": "add_custom",
        "formula": "z = x + y",
        "shape": [int(shape[0]), int(shape[1])],
        "rank": 2,
        "dtype": "float16",
        "storage_dtype": "<f2",
        "format": "ND",
        "order": "row-major",
        "endianness": "little",
        "element_count": int(golden.size),
        "seed": int(args.seed),
        "value_range": float(args.value_range),
        "rtol": float(args.rtol),
        "atol": float(args.atol),
        "files": files,
    }
    meta_path = output_dir / "meta.json"
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=True)
        handle.write("\n")

    print("[gen_data] add_custom test data generated")
    print(f"[gen_data] shape       : [{shape[0]}, {shape[1]}]")
    print(f"[gen_data] elements    : {golden.size}")
    print(f"[gen_data] output dir  : {output_dir}")
    for key, filename in files.items():
        print(f"[gen_data] {key:<9}: {output_dir / filename}")
    print(f"[gen_data] metadata    : {meta_path}")
    print(
        f"[gen_data] tolerance   : rtol={args.rtol:g}, atol={args.atol:g}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
