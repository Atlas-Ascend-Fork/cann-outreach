#!/usr/bin/env python3
"""Generate float16 inputs and the golden output for add_custom.

The generated files are raw little-endian float16 binary arrays with logical
shape [N2, N1]. They are consumed by build/add_custom and verify_result.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover - only a user-facing hint
    print("[ERROR] numpy is required: python3 -m pip install numpy", file=sys.stderr)
    raise SystemExit(1)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DTYPE = np.dtype("<f2")  # IEEE 754 binary16, little-endian


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate inputs/golden data for the add_custom operator."
    )
    parser.add_argument("--n2", type=int, default=8, help="shape[0] (default: 8)")
    parser.add_argument("--n1", type=int, default=2048, help="shape[1] (default: 2048)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"output directory (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument("--seed", type=int, default=2026, help="random seed (default: 2026)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.n2 <= 0 or args.n1 <= 0:
        print("[ERROR] N2 and N1 must be positive integers", file=sys.stderr)
        return 1

    total = args.n2 * args.n1
    if total > 0xFFFFFFFF:
        print(
            f"[ERROR] N2 * N1 = {total} exceeds the uint32_t limit of the tiling",
            file=sys.stderr,
        )
        return 1

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Remove a result from a previous run so a failed current run cannot be
    # mistaken for a valid new result by the verifier.
    stale_output = out_dir / "output_z.bin"
    if stale_output.exists():
        stale_output.unlink()

    rng = np.random.default_rng(args.seed)
    x = rng.uniform(-1.0, 1.0, size=(args.n2, args.n1)).astype(DTYPE)
    y = rng.uniform(-1.0, 1.0, size=(args.n2, args.n1)).astype(DTYPE)

    # Compute the reference in float32 and round once to float16, matching the
    # single-rounded vector Add performed by the Ascend C kernel.
    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(DTYPE)

    x_path = out_dir / "input_x.bin"
    y_path = out_dir / "input_y.bin"
    golden_path = out_dir / "golden_z.bin"
    x.tofile(x_path)
    y.tofile(y_path)
    golden.tofile(golden_path)

    meta = {
        "operator": "add_custom",
        "formula": "z = x + y",
        "shape": [args.n2, args.n1],
        "dtype": "float16",
        "format": "ND",
        "byte_order": "little-endian",
        "seed": args.seed,
        "files": {
            "x": x_path.name,
            "y": y_path.name,
            "golden": golden_path.name,
        },
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[INFO] generated shape=[{args.n2}, {args.n1}], dtype=float16, format=ND")
    print(f"[INFO] data directory: {out_dir}")
    print(f"[INFO] files: {x_path.name}, {y_path.name}, {golden_path.name}, {meta_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
