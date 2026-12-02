#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline and on-device verification entry for the Atanh operator.

Modes:
  offline  Replicate host tiling + kernel formula in NumPy and compare with
           numpy.arctanh. Does not need CANN or an NPU.
  compare  Compare an existing output.bin with golden.bin (wrapper around
           verify_result.py).
  gen      Only generate input_x.bin and golden.bin.

This script does not compile or launch the NPU operator.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gen_data import golden_arctanh, make_input, parse_shape  # noqa: E402
from verify_result import compare_fp16  # noqa: E402

ALIGN_NUM = 16
MAX_CORE_NUM = 8
MAX_TILE_LENGTH = 2048


def align_up(value: int, align: int) -> int:
    if align == 0:
        return value
    return (value + align - 1) // align * align


def calc_tile_info(length: int, tile_length: int) -> tuple[int, int]:
    if length == 0 or tile_length == 0:
        return 0, 0
    tile_num = (length + tile_length - 1) // tile_length
    last_tile_length = length - (tile_num - 1) * tile_length
    return tile_num, last_tile_length


def host_tiling(total_length: int) -> dict:
    """Mirror of optiling::TilingFunc in op_host/atanh.cpp."""
    block_dim = MAX_CORE_NUM
    if total_length == 0:
        block_dim = 1
    elif total_length < block_dim:
        block_dim = total_length

    tail_length = 0 if block_dim == 0 else total_length // block_dim
    former_num = 0 if block_dim == 0 else total_length % block_dim
    former_length = tail_length if former_num == 0 else tail_length + 1

    max_block_length = former_length if former_num > 0 else tail_length
    tile_length = MAX_TILE_LENGTH
    if max_block_length < tile_length:
        tile_length = align_up(max_block_length, ALIGN_NUM) or ALIGN_NUM

    former_tile_num, former_last = calc_tile_info(former_length, tile_length)
    tail_tile_num, tail_last = calc_tile_info(tail_length, tile_length)
    return {
        "totalLength": total_length,
        "blockDim": block_dim,
        "tileLength": tile_length,
        "formerNum": former_num,
        "formerLength": former_length,
        "tailLength": tail_length,
        "formerTileNum": former_tile_num,
        "tailTileNum": tail_tile_num,
        "formerLastTileLength": former_last,
        "tailLastTileLength": tail_last,
    }


def kernel_formula(x: np.ndarray) -> np.ndarray:
    """Mirror of KernelAtanh::Compute: 0.5 * ln((1+x)/(1-x)) in fp32, then fp16."""
    x32 = x.astype(np.float32)
    one_plus = x32 + np.float32(1.0)
    one_minus = np.float32(1.0) - x32
    with np.errstate(divide="ignore", invalid="ignore"):
        y32 = np.float32(0.5) * np.log(one_plus / one_minus)
    return y32.astype(np.float16)


def apply_tiled(x: np.ndarray, tiling: dict) -> np.ndarray:
    """Walk the same former/tail + last-tile split as the kernel and apply the formula."""
    y = np.empty_like(x)
    flat_x = x.reshape(-1)
    flat_y = y.reshape(-1)
    total = flat_x.size
    block_dim = tiling["blockDim"]
    former_num = tiling["formerNum"]
    former_length = tiling["formerLength"]
    tail_length = tiling["tailLength"]
    tile_length = tiling["tileLength"]

    for block_idx in range(block_dim):
        if block_idx < former_num:
            block_length = former_length
            offset = block_idx * former_length
            tile_num = tiling["formerTileNum"]
            last_tile_length = tiling["formerLastTileLength"]
        else:
            block_length = tail_length
            offset = former_num * former_length + (block_idx - former_num) * tail_length
            tile_num = tiling["tailTileNum"]
            last_tile_length = tiling["tailLastTileLength"]

        if block_length == 0 or tile_num == 0:
            continue
        end = offset + block_length
        if end > total:
            raise RuntimeError(
                "tiling overflow: offset=%s, length=%s, total=%s" % (offset, block_length, total)
            )

        cursor = offset
        for tile_i in range(tile_num):
            cur_len = last_tile_length if tile_i == tile_num - 1 else tile_length
            flat_y[cursor : cursor + cur_len] = kernel_formula(flat_x[cursor : cursor + cur_len])
            cursor += cur_len
        if cursor != end:
            raise RuntimeError(
                "tile coverage mismatch on core %s: %s vs %s" % (block_idx, cursor, end)
            )
    return y


def run_offline(shape, seed: int) -> int:
    x = make_input(shape, seed)
    tiling = host_tiling(int(x.size))
    y_kernel = apply_tiled(x, tiling)
    y_golden = golden_arctanh(x)

    print("=== offline Atanh verification ===")
    print("shape     : %s" % list(shape))
    print("elements  : %s" % x.size)
    print("tiling    : " + ", ".join("%s=%s" % (k, v) for k, v in tiling.items()))

    ok, msg = compare_fp16(y_kernel.reshape(-1), y_golden.reshape(-1), 1e-3, 1e-3, 1e-3)
    print("kernel vs numpy.arctanh:", msg)
    if not ok:
        return 1
    print("INFO: you have passed the Precision!")
    return 0


def run_gen(shape, seed: int, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    x = make_input(shape, seed)
    y = golden_arctanh(x)
    (out_dir / "input_x.bin").write_bytes(x.tobytes())
    (out_dir / "golden.bin").write_bytes(y.tobytes())
    (out_dir / "shape.txt").write_text(
        " ".join(str(v) for v in shape) + "\n%s\n" % x.size, encoding="utf-8"
    )
    print("wrote %s and %s shape=%s" % (out_dir / "input_x.bin", out_dir / "golden.bin", list(shape)))
    return 0


def run_compare(output: Path, golden: Path) -> int:
    actual = np.fromfile(output, dtype=np.float16)
    ref = np.fromfile(golden, dtype=np.float16)
    if actual.size != ref.size:
        print(
            "ERROR: length mismatch: actual %s vs golden %s" % (actual.size, ref.size),
            file=sys.stderr,
        )
        return 1
    ok, msg = compare_fp16(actual, ref, 1e-3, 1e-3, 1e-3)
    print(msg)
    if ok:
        print("INFO: you have passed the Precision!")
        return 0
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the Atanh custom operator")
    parser.add_argument(
        "mode",
        nargs="?",
        default="offline",
        choices=("offline", "gen", "compare"),
        help="offline (default): no NPU; gen: write bins; compare: output vs golden",
    )
    parser.add_argument("--shape", default="2,3,5,7", help="4D shape N4,N3,N2,N1")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", default=".", help="directory for generated bins")
    parser.add_argument("--output", default="", help="operator output bin (compare mode)")
    parser.add_argument("--golden", default="", help="golden bin (compare mode)")
    args = parser.parse_args()

    if args.mode == "offline":
        return run_offline(parse_shape(args.shape), args.seed)
    if args.mode == "gen":
        return run_gen(parse_shape(args.shape), args.seed, Path(args.out_dir))
    output = Path(args.output) if args.output else Path(args.out_dir) / "output.bin"
    golden = Path(args.golden) if args.golden else Path(args.out_dir) / "golden.bin"
    if not output.is_file() or not golden.is_file():
        print(
            "ERROR: compare mode needs --output and --golden (or files under --out-dir)",
            file=sys.stderr,
        )
        return 1
    return run_compare(output, golden)


if __name__ == "__main__":
    raise SystemExit(main())
