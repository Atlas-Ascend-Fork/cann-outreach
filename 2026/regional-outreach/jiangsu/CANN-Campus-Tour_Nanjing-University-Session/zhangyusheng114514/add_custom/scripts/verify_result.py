#!/usr/bin/env python3
"""Verify data/output_z.bin against data/golden_z.bin for add_custom."""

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
DTYPE = np.dtype("<f2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify add_custom output precision against the golden result."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"directory containing meta.json/golden_z.bin/output_z.bin "
        f"(default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--atol", type=float, default=2.0e-3, help="absolute tolerance (default: 2e-3)"
    )
    parser.add_argument(
        "--rtol", type=float, default=1.0e-3, help="relative tolerance (default: 1e-3)"
    )
    parser.add_argument(
        "--max-print", type=int, default=5, help="maximum mismatch rows to print (default: 5)"
    )
    return parser.parse_args()


def load_array(path: Path, shape: tuple[int, int]) -> np.ndarray:
    raw = np.fromfile(path, dtype=DTYPE)
    expected = shape[0] * shape[1]
    if raw.size != expected:
        raise ValueError(
            f"{path} contains {raw.size} float16 values, expected {expected} for shape {shape}"
        )
    return raw.reshape(shape)


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    meta_path = data_dir / "meta.json"
    output_path = data_dir / "output_z.bin"
    golden_path = data_dir / "golden_z.bin"

    for path in (meta_path, output_path, golden_path):
        if not path.is_file():
            print(f"[ERROR] missing file: {path}", file=sys.stderr)
            if path == output_path:
                print(
                    "        Run: ./build/add_custom <N2> <N1> <blockDim> first.",
                    file=sys.stderr,
                )
            return 1

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    shape_value = meta.get("shape")
    if not isinstance(shape_value, list) or len(shape_value) != 2:
        print("[ERROR] meta.json must contain a 2-D shape", file=sys.stderr)
        return 1
    shape = (int(shape_value[0]), int(shape_value[1]))

    try:
        actual = load_array(output_path, shape)
        golden = load_array(golden_path, shape)
    except ValueError as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1

    if not np.all(np.isfinite(actual)):
        print("[ERROR] output contains NaN or Inf", file=sys.stderr)
        return 1

    actual_f32 = actual.astype(np.float32)
    golden_f32 = golden.astype(np.float32)
    abs_error = np.abs(actual_f32 - golden_f32)
    denom = np.abs(golden_f32)
    rel_error = np.divide(
        abs_error,
        denom,
        out=np.zeros_like(abs_error),
        where=denom > np.finfo(np.float32).tiny,
    )
    tolerance = args.atol + args.rtol * denom
    mismatches = abs_error > tolerance

    mismatch_count = int(np.count_nonzero(mismatches))
    total = int(actual.size)
    max_abs = float(np.max(abs_error)) if total else 0.0
    max_rel = float(np.max(rel_error)) if total else 0.0

    print(f"[INFO] shape={shape}, dtype=float16, format=ND, elements={total}")
    print(f"[INFO] atol={args.atol:g}, rtol={args.rtol:g}")
    print(f"[INFO] max_abs_error={max_abs:.6e}, max_rel_error={max_rel:.6e}")

    if mismatch_count:
        print(
            f"[ERROR] verification FAILED: {mismatch_count}/{total} elements exceed tolerance",
            file=sys.stderr,
        )
        indices = np.argwhere(mismatches)[: max(0, args.max_print)]
        for row, col in indices:
            index = int(row) * shape[1] + int(col)
            print(
                f"        index={index} (row={int(row)}, col={int(col)}): "
                f"actual={float(actual[row, col]):.6g}, "
                f"golden={float(golden[row, col]):.6g}, "
                f"abs_error={float(abs_error[row, col]):.6e}",
                file=sys.stderr,
            )
        return 1

    print(f"[PASS] add_custom verification passed: {total}/{total} elements within tolerance")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
