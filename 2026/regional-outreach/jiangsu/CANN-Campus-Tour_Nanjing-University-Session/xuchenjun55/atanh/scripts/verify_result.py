#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare an Atanh output bin against the golden bin (float16)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def compare_fp16(
    actual: np.ndarray,
    golden: np.ndarray,
    rtol: float,
    atol: float,
    min_threshold: float,
) -> tuple[bool, str]:
    if actual.shape != golden.shape:
        return False, f"shape mismatch: actual {actual.shape} vs golden {golden.shape}"

    a = actual.astype(np.float32)
    g = golden.astype(np.float32)
    # Skip NaN pairs (domain violations) but fail if only one side is NaN.
    both_nan = np.isnan(a) & np.isnan(g)
    one_nan = np.isnan(a) ^ np.isnan(g)
    if np.any(one_nan):
        idx = int(np.argmax(one_nan))
        return False, f"NaN mismatch at flat index {idx}: actual={a[idx]}, golden={g[idx]}"

    diff = np.abs(a - g)
    denom = np.maximum(np.abs(g), min_threshold)
    rel = diff / denom
    mask = ~both_nan
    ok = np.ones(a.shape, dtype=bool)
    ok[mask] = (rel[mask] <= rtol) | (diff[mask] <= atol)

    fail = int(np.size(ok) - np.count_nonzero(ok))
    max_abs = float(diff[mask].max()) if np.any(mask) else 0.0
    max_rel = float(rel[mask].max()) if np.any(mask) else 0.0
    if fail > 0:
        idx = int(np.argmax(np.where(ok, -1.0, rel)))
        return (
            False,
            "precision failed: "
            f"fail_count={fail}/{np.size(ok)}, max_abs={max_abs:.6e}, max_rel={max_rel:.6e}, "
            f"first_bad_index={idx}, actual={a[idx]}, golden={g[idx]}",
        )
    return True, f"precision passed: count={np.size(ok)}, max_abs={max_abs:.6e}, max_rel={max_rel:.6e}"


def load_f16(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.float16)
    if raw.size == 0:
        raise ValueError(f"empty or unreadable file: {path}")
    return raw


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Atanh output.bin with golden.bin")
    parser.add_argument("--output", required=True, help="operator output bin (float16)")
    parser.add_argument("--golden", required=True, help="golden bin (float16)")
    parser.add_argument("--rtol", type=float, default=1e-3, help="relative tolerance")
    parser.add_argument("--atol", type=float, default=1e-3, help="absolute tolerance")
    parser.add_argument(
        "--min-threshold",
        type=float,
        default=1e-3,
        help="minimum denominator for relative error (fp16-friendly)",
    )
    args = parser.parse_args()

    actual = load_f16(Path(args.output))
    golden = load_f16(Path(args.golden))
    if actual.size != golden.size:
        print(
            f"ERROR: length mismatch: actual {actual.size} vs golden {golden.size}",
            file=sys.stderr,
        )
        return 1

    ok, msg = compare_fp16(actual, golden, args.rtol, args.atol, args.min_threshold)
    print(msg)
    if ok:
        print("INFO: you have passed the Precision!")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
