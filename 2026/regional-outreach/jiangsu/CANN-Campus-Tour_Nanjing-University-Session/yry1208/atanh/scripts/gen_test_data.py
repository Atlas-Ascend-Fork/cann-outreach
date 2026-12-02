#!/usr/bin/env python3
"""Generate reproducible float16 test data for add_custom.

Files written to the output directory:
  x.bin            input x, little-endian float16
  y.bin            input y, little-endian float16
  z_expected.bin   CPU reference output, z = x + y rounded to float16
  meta.json        shape, dtype and generation settings

Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import json
import random
import struct
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_shape(value: str) -> int:
    try:
        dim = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid dimension: {value!r}") from exc
    if dim < 0:
        raise argparse.ArgumentTypeError("shape dimensions must be non-negative")
    return dim


def round_to_float16(values: list[float]) -> list[float]:
    """Round every Python float to IEEE binary16 (round-to-nearest-even)."""
    if not values:
        return []
    fmt = f"<{len(values)}e"
    return list(struct.unpack(fmt, struct.pack(fmt, *values)))


def write_float16(path: Path, values: list[float]) -> None:
    if not values:
        path.write_bytes(b"")
        return
    fmt = f"<{len(values)}e"
    path.write_bytes(struct.pack(fmt, *values))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate float16 inputs and a reference output for add_custom."
    )
    parser.add_argument(
        "--shape",
        nargs=2,
        metavar=("N2", "N1"),
        type=parse_shape,
        default=[8, 2048],
        help="2-D tensor shape (default: 8 2048)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="pseudo-random seed (default: 2026)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "build" / "test_data",
        help="output directory (default: <project>/build/test_data)",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    n2, n1 = args.shape
    count = n2 * n1
    out_dir: Path = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    x = round_to_float16([rng.uniform(-1.0, 1.0) for _ in range(count)])
    y = round_to_float16([rng.uniform(-1.0, 1.0) for _ in range(count)])
    z = round_to_float16([a + b for a, b in zip(x, y)])

    write_float16(out_dir / "x.bin", x)
    write_float16(out_dir / "y.bin", y)
    write_float16(out_dir / "z_expected.bin", z)

    meta = {
        "operator": "AddCustom",
        "formula": "z = x + y",
        "dtype": "float16",
        "format": "ND",
        "shape": [n2, n1],
        "element_count": count,
        "seed": args.seed,
        "value_distribution": "uniform[-1.0, 1.0]",
        "files": {
            "x": "x.bin",
            "y": "y.bin",
            "expected": "z_expected.bin",
        },
        "suggested_check": {
            "atol": 0.001,
            "rtol": 0.001,
        },
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"Generated {count} float16 elements for shape [{n2}, {n1}]")
    print(f"Output directory: {out_dir}")
    print("  x.bin, y.bin, z_expected.bin, meta.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
