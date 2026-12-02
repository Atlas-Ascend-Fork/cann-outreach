#!/usr/bin/env python3
"""Offline correctness checks for the add_custom project.

This script has two independent parts:

1. A float16 reference check for z = x + y on representative 2-D shapes.
2. A model of the Host tiling algorithm that checks coverage, alignment and
   UB budget invariants for many flattened tensor lengths.

It intentionally does not execute the Ascend kernel. An on-device test needs a
built/installed custom operator package and an Ascend device.
"""

from __future__ import annotations

import math
import random
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Must stay in sync with op_host/add_custom.cpp.
BUFFER_NUM = 2
ELEMENT_BYTES = 2
ALIGN_ELEMENTS = 32 // ELEMENT_BYTES
RESERVED_UB_BYTES = 2048
TILES_PER_BLOCK = 8
MIN_ELEMENTS_PER_CORE = 2048


def to_fp16(value: float) -> float:
    """Round a Python float to IEEE-754 binary16."""
    return struct.unpack("<e", struct.pack("<e", float(value)))[0]


def fp16_add(lhs: float, rhs: float) -> float:
    return to_fp16(to_fp16(lhs) + to_fp16(rhs))


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def align_down(value: int, alignment: int) -> int:
    return (value // alignment) * alignment


def align_up(value: int, alignment: int) -> int:
    return ceil_div(value, alignment) * alignment


def calculate_tiling(total: int, core_num: int = 20, ub_size: int = 192 * 1024):
    """Mirror optiling::TilingFunc's arithmetic."""
    if total == 0:
        return 1, 0, 0, 0

    block_dim = min(core_num, max(1, ceil_div(total, MIN_ELEMENTS_PER_CORE)))
    block_length = ceil_div(total, block_dim)
    block_dim = ceil_div(total, block_length)

    bytes_per_element = ELEMENT_BYTES * 3 * BUFFER_NUM
    usable_ub = max(ub_size - RESERVED_UB_BYTES, 0)
    max_tile = align_down(usable_ub // bytes_per_element, ALIGN_ELEMENTS)
    max_tile = max(max_tile, ALIGN_ELEMENTS)

    desired = max(ceil_div(block_length, TILES_PER_BLOCK), ALIGN_ELEMENTS)
    desired = align_up(desired, ALIGN_ELEMENTS)
    tile_length = min(desired, max_tile)
    tile_num = ceil_div(block_length, tile_length)
    return block_dim, block_length, tile_length, tile_num


def test_fp16_reference() -> None:
    shapes = [(1, 1), (2, 3), (17, 31), (64, 128), (0, 5)]
    for rows, cols in shapes:
        count = rows * cols
        x = [to_fp16(((i * 37) % 101 - 50) / 8.0) for i in range(count)]
        y = [to_fp16(((i * 19) % 89 - 44) / 16.0) for i in range(count)]
        z = [fp16_add(a, b) for a, b in zip(x, y)]
        assert len(z) == count
        for index, (a, b, result) in enumerate(zip(x, y, z)):
            expected = to_fp16(a + b)
            if result != expected:
                raise AssertionError(
                    f"shape={(rows, cols)} index={index}: {a} + {b} -> {result}, "
                    f"expected {expected}"
                )
        assert all(math.isfinite(value) for value in z)
    print(f"[ok] float16 reference: {len(shapes)} 2-D shapes")


def check_tiling_case(total: int, core_num: int, ub_size: int) -> None:
    block_dim, block_length, tile_length, tile_num = calculate_tiling(
        total, core_num=core_num, ub_size=ub_size
    )
    label = f"total={total}, cores={core_num}, ub={ub_size}"

    if total == 0:
        assert (block_dim, block_length, tile_length, tile_num) == (1, 0, 0, 0), label
        return

    assert 1 <= block_dim <= core_num, label
    assert block_length > 0, label
    assert tile_length > 0, label
    assert tile_length % ALIGN_ELEMENTS == 0, label
    assert block_dim == ceil_div(total, block_length), label
    assert tile_num == ceil_div(block_length, tile_length), label

    buffer_bytes = tile_length * ELEMENT_BYTES * 3 * BUFFER_NUM
    assert buffer_bytes <= ub_size, label

    covered = 0
    for block_index in range(block_dim):
        start = block_index * block_length
        count = min(block_length, max(total - start, 0))
        if count <= 0:
            continue
        covered += count
        loops = ceil_div(count, tile_length)
        assert loops <= tile_num, label
        tile_covered = sum(
            min(tile_length, count - tile_index * tile_length) for tile_index in range(loops)
        )
        assert tile_covered == count, label
    assert covered == total, label


def test_tiling_invariants() -> None:
    edge_totals = [
        0,
        1,
        15,
        16,
        17,
        2047,
        2048,
        2049,
        4097,
        65535,
        100003,
        1_000_000,
        2**31,
        2**32 - 1,
    ]
    rng = random.Random(20261129)
    random_totals = [rng.randint(1, 10_000_000) for _ in range(120)]

    cases = 0
    for total in edge_totals + random_totals:
        for core_num in (1, 8, 20, 24):
            for ub_size in (96 * 1024, 192 * 1024, 256 * 1024):
                check_tiling_case(total, core_num, ub_size)
                cases += 1
    print(f"[ok] tiling invariants: {cases} cases")


def check_constants_match_host() -> None:
    host = (ROOT / "op_host" / "add_custom.cpp").read_text(encoding="utf-8")
    required = [
        "constexpr uint32_t kBufferNum = 2U;",
        "constexpr uint32_t kReservedUbBytes = 2048U;",
        "constexpr uint32_t kTilesPerBlock = 8U;",
        "constexpr uint32_t kMinElementsPerCore = 2048U;",
        "constexpr uint32_t kAlignElements = 32U / kElementBytes;",
    ]
    for marker in required:
        if marker not in host:
            raise AssertionError(f"host tiling constant drifted: {marker!r}")
    print("[ok] tiling constants match op_host/add_custom.cpp")


def main() -> int:
    try:
        test_fp16_reference()
        test_tiling_invariants()
        check_constants_match_host()
    except (AssertionError, OSError, SyntaxError) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    print("PASS: offline add_custom checks passed (no NPU required).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
