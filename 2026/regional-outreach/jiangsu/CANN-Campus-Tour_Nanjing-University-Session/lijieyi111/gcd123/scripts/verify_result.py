#!/usr/bin/env python3
"""Compare gcd123 float16 output files against the reference output.

Examples:
    python3 verify_result.py --expected expected.bin --actual out.bin
    python3 verify_result.py --case-dir /tmp/gcd123_cases --actual-dir /tmp/gcd123_results

The comparison is bit-exact.  gcd123 writes the mathematically exact integer
result rounded once to float16, so an implementation must match the expected
bit pattern rather than merely be close in floating-point value.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

from gcd123_reference import fp16_bits_to_float


def read_half_bits(path: Path) -> List[int]:
    data = path.read_bytes()
    if len(data) % 2 != 0:
        raise ValueError(f"{path}: byte length {len(data)} is not a multiple of 2")
    return list(struct.unpack("<" + "H" * (len(data) // 2), data))


def compare_bits(expected: Sequence[int], actual: Sequence[int], label: str, verbose: bool) -> bool:
    if len(expected) != len(actual):
        print(f"FAIL {label}: element count {len(actual)} != {len(expected)}", file=sys.stderr)
        return False

    mismatches = [index for index, (want, got) in enumerate(zip(expected, actual)) if int(want) != int(got)]
    if not mismatches:
        if verbose:
            print(f"PASS {label}: {len(expected)} elements")
        return True

    print(f"FAIL {label}: {len(mismatches)}/{len(expected)} elements differ", file=sys.stderr)
    for index in mismatches[:10]:
        want = expected[index]
        got = actual[index]
        print(
            f"  [{index}] expected 0x{want:04X} ({fp16_bits_to_float(want)!r}), "
            f"got 0x{got:04X} ({fp16_bits_to_float(got)!r})",
            file=sys.stderr,
        )
    if len(mismatches) > 10:
        print(f"  ... {len(mismatches) - 10} more mismatches", file=sys.stderr)
    return False


def compare_files(expected_path: Path, actual_path: Path, label: str, verbose: bool) -> bool:
    expected = read_half_bits(expected_path)
    actual = read_half_bits(actual_path)
    return compare_bits(expected, actual, label, verbose)


def compare_case_directory(case_dir: Path, actual_dir: Path, verbose: bool) -> Tuple[int, int]:
    index_path = case_dir / "cases.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"missing {index_path}")
    data = json.loads(index_path.read_text(encoding="utf-8"))
    cases = data.get("cases")
    if not isinstance(cases, list):
        raise ValueError(f"{index_path}: missing cases list")

    passed = 0
    failed = 0
    for case in cases:
        case_id = case["id"]
        expected_path = case_dir / case["out"]["expected_file"]
        actual_path = actual_dir / case["out"]["file"]
        if not actual_path.is_file():
            print(f"FAIL {case_id}: missing actual output {actual_path}", file=sys.stderr)
            failed += 1
            continue
        if compare_files(expected_path, actual_path, f"{case_id}/{case['name']}", verbose):
            passed += 1
        else:
            failed += 1
    return passed, failed


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify gcd123 float16 outputs")
    parser.add_argument("--expected", type=Path, help="Reference output .bin for a single case")
    parser.add_argument("--actual", type=Path, help="Actual output .bin for a single case")
    parser.add_argument("--case-dir", type=Path, help="Directory produced by gen_testdata.py")
    parser.add_argument("--actual-dir", type=Path, help="Directory containing case_NNN_out.bin results")
    parser.add_argument("--verbose", action="store_true", help="Print PASS lines")
    args = parser.parse_args()

    single = args.expected is not None or args.actual is not None
    batch = args.case_dir is not None or args.actual_dir is not None
    if single and batch:
        parser.error("use either --expected/--actual or --case-dir/--actual-dir")
    if single:
        if args.expected is None or args.actual is None:
            parser.error("--expected and --actual must be supplied together")
        try:
            ok = compare_files(args.expected, args.actual, "single case", True)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if not ok:
            return 1
        print("PASS: output matches the reference bit-for-bit")
        return 0
    if batch:
        if args.case_dir is None or args.actual_dir is None:
            parser.error("--case-dir and --actual-dir must be supplied together")
        try:
            passed, failed = compare_case_directory(args.case_dir, args.actual_dir, args.verbose)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"RESULT: {passed} passed, {failed} failed")
        return 0 if failed == 0 else 1

    parser.error("no comparison mode selected; see --help")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
