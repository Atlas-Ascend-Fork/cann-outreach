#!/usr/bin/env python3
"""Compare the actual add_custom output with the generated golden output.

Both files are raw little-endian float16 arrays.  The expected shape and
default tolerances are read from meta.json (written by gen_data.py), and can
be overridden on the command line.

Typical use:
    python3 scripts/verify_result.py --data-dir ./data --actual ./data/z.bin

Exit code 0 means all elements passed; 1 means data/verification failed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify add_custom output against golden.bin.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="directory containing golden.bin and meta.json",
    )
    parser.add_argument(
        "--actual",
        type=Path,
        default=None,
        help="operator output file (default: <data-dir>/z.bin)",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=None,
        help="golden file (default: <data-dir>/golden.bin)",
    )
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        metavar=("N2", "N1"),
        default=None,
        help="override the shape stored in meta.json",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=None,
        help="override the relative tolerance from meta.json",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=None,
        help="override the absolute tolerance from meta.json",
    )
    parser.add_argument(
        "--max-print",
        type=int,
        default=5,
        help="maximum number of mismatching elements to print",
    )
    return parser


def load_meta(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def read_fp16(path: Path) -> np.ndarray:
    if not path.is_file():
        raise ValueError(f"file not found: {path}")
    try:
        return np.fromfile(path, dtype=np.dtype("<f2"))
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    golden_path = (
        args.golden.expanduser().resolve()
        if args.golden is not None
        else data_dir / "golden.bin"
    )
    actual_path = (
        args.actual.expanduser().resolve()
        if args.actual is not None
        else data_dir / "z.bin"
    )

    try:
        meta = load_meta(data_dir / "meta.json")
    except ValueError as exc:
        parser.error(str(exc))

    if meta.get("dtype") not in (None, "float16"):
        parser.error(f"meta.json dtype must be float16, got {meta.get('dtype')!r}")

    shape_values: Optional[Tuple[int, int]] = None
    if args.shape is not None:
        shape_values = (int(args.shape[0]), int(args.shape[1]))
    elif "shape" in meta:
        raw_shape = meta["shape"]
        if not isinstance(raw_shape, list) or len(raw_shape) != 2:
            parser.error("meta.json shape must be a 2-element list")
        shape_values = (int(raw_shape[0]), int(raw_shape[1]))

    if shape_values is None:
        parser.error("shape is missing; pass --shape N2 N1 or provide meta.json")
    if shape_values[0] <= 0 or shape_values[1] <= 0:
        parser.error("both shape dimensions must be positive")

    rtol = float(meta.get("rtol", 1e-3)) if args.rtol is None else float(args.rtol)
    atol = float(meta.get("atol", 1e-3)) if args.atol is None else float(args.atol)
    if rtol < 0.0 or atol < 0.0:
        parser.error("rtol and atol must be non-negative")
    if args.max_print < 0:
        parser.error("--max-print must be non-negative")

    try:
        golden = read_fp16(golden_path)
        actual = read_fp16(actual_path)
    except ValueError as exc:
        print(f"[verify] ERROR: {exc}", file=sys.stderr)
        return 1

    expected_count = shape_values[0] * shape_values[1]
    print(
        f"[verify] shape=[{shape_values[0]}, {shape_values[1]}], "
        f"expected_elements={expected_count}"
    )
    print(f"[verify] golden={golden_path}")
    print(f"[verify] actual={actual_path}")

    if golden.size != expected_count:
        print(
            f"[verify] ERROR: golden has {golden.size} elements, "
            f"expected {expected_count}",
            file=sys.stderr,
        )
        return 1
    if actual.size != expected_count:
        print(
            f"[verify] ERROR: actual has {actual.size} elements, "
            f"expected {expected_count}",
            file=sys.stderr,
        )
        return 1

    golden_f32 = golden.astype(np.float32)
    actual_f32 = actual.astype(np.float32)

    # Exact equality also covers matching +inf/-inf and NaN==NaN pairs.
    both_nan = np.isnan(golden_f32) & np.isnan(actual_f32)
    equal = (golden_f32 == actual_f32) | both_nan
    diff = np.abs(actual_f32 - golden_f32)
    tolerance = atol + rtol * np.abs(golden_f32)
    within_tolerance = diff <= tolerance
    mismatch = ~(equal | within_tolerance)
    mismatch_count = int(np.count_nonzero(mismatch))

    finite_diff = diff[np.isfinite(diff)]
    max_abs = float(np.max(finite_diff)) if finite_diff.size > 0 else math.nan
    denominator = np.maximum(np.abs(golden_f32), np.finfo(np.float32).tiny)
    rel_diff = diff / denominator
    finite_rel = rel_diff[np.isfinite(rel_diff)]
    max_rel = float(np.max(finite_rel)) if finite_rel.size > 0 else math.nan

    print(f"[verify] elements={golden.size}, mismatches={mismatch_count}")
    if math.isnan(max_abs):
        print(f"[verify] max_abs_error=inf/nan, max_rel_error={max_rel:.6g}")
    else:
        print(f"[verify] max_abs_error={max_abs:.6g}, max_rel_error={max_rel:.6g}")
    print(f"[verify] tolerance: atol={atol:g}, rtol={rtol:g}")

    if mismatch_count == 0:
        print("[verify] PASS")
        return 0

    print(
        f"[verify] FAIL: {mismatch_count} element(s) outside tolerance",
        file=sys.stderr,
    )
    indices = np.flatnonzero(mismatch)
    for flat_index in indices[: args.max_print]:
        row, col = np.unravel_index(int(flat_index), shape_values)
        actual_value = actual.reshape(-1)[flat_index]
        golden_value = golden.reshape(-1)[flat_index]
        diff_value = diff.reshape(-1)[flat_index]
        print(
            f"  [{int(row)}, {int(col)}] actual={float(actual_value):.7g} "
            f"golden={float(golden_value):.7g} abs_diff={float(diff_value):.7g}",
            file=sys.stderr,
        )
    if mismatch_count > args.max_print:
        print(
            f"  ... {mismatch_count - args.max_print} more mismatch(es) omitted",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
