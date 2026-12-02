#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate 4D ND float16 input and numpy.arctanh golden data for Atanh."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_shape(text: str) -> tuple[int, int, int, int]:
    parts = [int(x) for x in text.replace("x", ",").split(",") if x.strip() != ""]
    if len(parts) != 4:
        raise ValueError("shape must be 4 integers, e.g. 2,3,5,7")
    if any(v <= 0 for v in parts):
        raise ValueError("each dimension must be positive")
    return parts[0], parts[1], parts[2], parts[3]


def make_input(shape: tuple[int, ...], seed: int) -> np.ndarray:
    """Values strictly inside (-1, 1), including negatives, zero and near-boundary points."""
    rng = np.random.default_rng(seed)
    n4, n3, n2, n1 = shape
    total = n4 * n3 * n2 * n1
    # Stay a little inside the open interval so float16 rounding cannot snap to +/-1.
    data = rng.uniform(-0.95, 0.95, size=total).astype(np.float32)
    if total >= 8:
        specials = np.array(
            [0.0, -0.0, 0.25, -0.25, 0.5, -0.5, 0.9, -0.9, 0.99, -0.99],
            dtype=np.float32,
        )
        data[: min(total, specials.size)] = specials[: min(total, specials.size)]
    data = np.clip(data, -0.99, 0.99)
    return data.reshape(shape).astype(np.float16)


def golden_arctanh(x: np.ndarray) -> np.ndarray:
    """Reference: arctanh in fp32, then round to fp16 (matches CAST_RINT / numpy)."""
    return np.arctanh(x.astype(np.float32)).astype(np.float16)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Atanh input and golden tensors")
    parser.add_argument(
        "--shape",
        default="2,3,5,7",
        help="4D shape N4,N3,N2,N1 (default 2,3,5,7, which has a leftover tail)",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--out-dir",
        default=".",
        help="directory to write input_x.bin, golden.bin and shape.txt",
    )
    args = parser.parse_args()

    shape = parse_shape(args.shape)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x = make_input(shape, args.seed)
    y = golden_arctanh(x)

    (out_dir / "input_x.bin").write_bytes(x.tobytes())
    (out_dir / "golden.bin").write_bytes(y.tobytes())
    (out_dir / "shape.txt").write_text(
        " ".join(str(v) for v in shape) + f"\n{x.size}\n",
        encoding="utf-8",
    )

    print(f"shape      : {list(shape)}")
    print(f"elements   : {x.size}")
    print(f"input_x    : {out_dir / 'input_x.bin'}")
    print(f"golden     : {out_dir / 'golden.bin'}")
    print(f"x range    : [{float(x.min()):.6f}, {float(x.max()):.6f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
