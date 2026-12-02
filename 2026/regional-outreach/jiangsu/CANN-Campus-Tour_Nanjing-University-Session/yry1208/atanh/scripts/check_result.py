#!/usr/bin/env python3
"""Compare an actual add_custom float16 output with the CPU reference.

Both files are raw little-endian float16 buffers. The script is hardware
independent and can be used with output copied back by any ACLNN/msOpST runner.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path


def read_float16(path: Path) -> list[float]:
    data = path.read_bytes()
    if len(data) % 2 != 0:
        raise ValueError(f"{path} is not a valid float16 buffer (odd byte count)")
    if not data:
        return []
    return [value[0] for value in struct.iter_unpack("<e", data)]


def is_close(actual: float, expected: float, atol: float, rtol: float) -> bool:
    if math.isnan(expected):
        return math.isnan(actual)
    if math.isnan(actual):
        return False
    if math.isinf(expected) or math.isinf(actual):
        return actual == expected
    return abs(actual - expected) <= atol + rtol * abs(expected)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify an add_custom result against z_expected.bin."
    )
    parser.add_argument("--actual", type=Path, required=True, help="output buffer from the operator")
    parser.add_argument(
        "--expected",
        type=Path,
        help="reference buffer (default: z_expected.bin next to --actual)",
    )
    parser.add_argument("--atol", type=float, default=1e-3, help="absolute tolerance (default: 1e-3)")
    parser.add_argument("--rtol", type=float, default=1e-3, help="relative tolerance (default: 1e-3)")
    parser.add_argument(
        "--max-report",
        type=int,
        default=5,
        help="number of mismatches to print (default: 5)",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    actual_path = args.actual.expanduser().resolve()
    expected_path = (
        args.expected.expanduser().resolve()
        if args.expected is not None
        else actual_path.parent / "z_expected.bin"
    )

    if not actual_path.is_file():
        print(f"ERROR: actual output not found: {actual_path}", file=sys.stderr)
        return 2
    if not expected_path.is_file():
        print(f"ERROR: expected output not found: {expected_path}", file=sys.stderr)
        return 2
    if args.atol < 0 or args.rtol < 0:
        print("ERROR: tolerances must be non-negative", file=sys.stderr)
        return 2

    try:
        actual = read_float16(actual_path)
        expected = read_float16(expected_path)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if len(actual) != len(expected):
        print(
            f"ERROR: element count differs: actual={len(actual)}, expected={len(expected)}",
            file=sys.stderr,
        )
        return 1

    mismatch_count = 0
    max_abs_error = 0.0
    reported = 0
    for index, (actual_value, expected_value) in enumerate(zip(actual, expected)):
        if math.isfinite(actual_value) and math.isfinite(expected_value):
            max_abs_error = max(max_abs_error, abs(actual_value - expected_value))
        if not is_close(actual_value, expected_value, args.atol, args.rtol):
            mismatch_count += 1
            if reported < args.max_report:
                print(
                    f"  mismatch[{index}]: actual={actual_value!r}, "
                    f"expected={expected_value!r}, "
                    f"abs_error={abs(actual_value - expected_value)!r}"
                )
                reported += 1

    print(f"Compared {len(expected)} float16 elements")
    print(f"  actual       : {actual_path}")
    print(f"  expected     : {expected_path}")
    print(f"  atol/rtol    : {args.atol} / {args.rtol}")
    print(f"  max |error|  : {max_abs_error:.8g}")
    print(f"  mismatches   : {mismatch_count}")

    if mismatch_count != 0:
        print("FAIL: add_custom output is outside the tolerance", file=sys.stderr)
        return 1

    print("PASS: add_custom output matches the reference")
    return 0


if __name__ == "__main__":
    sys.exit(main())
