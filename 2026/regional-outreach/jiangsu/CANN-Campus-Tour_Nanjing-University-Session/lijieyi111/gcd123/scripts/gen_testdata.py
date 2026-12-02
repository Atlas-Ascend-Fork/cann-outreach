#!/usr/bin/env python3
"""Generate deterministic binary test cases for gcd123.

Each case contains two float16 input tensors, the broadcast reference output,
and a cases.json index.  All binary values are little-endian IEEE-754
binary16.  The output directory is not part of the delivered project; use a
temporary or external directory.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

from gcd123_reference import float_to_fp16_bits, fp16_bits_to_float, gcd_tensor_bits


CASES: List[Dict[str, Any]] = [
    {
        "name": "broadcast_4d",
        "self_shape": [2, 1, 3, 1],
        "self_values": [6, 10, 14, 22, 26, 34],
        "other_shape": [1, 2, 1, 4],
        "other_values": [3, 5, 7, 11, 13, 17, 19, 23],
        "note": "Broadcast on axes 0, 1, 2 and 3; output is [2, 2, 3, 4].",
    },
    {
        "name": "same_shape_4d",
        "self_shape": [2, 2, 2, 2],
        "self_values": [12, 18, 20, 24, 30, 36, 40, 42, 48, 54, 60, 66, 72, 78, 84, 90],
        "other_shape": [2, 2, 2, 2],
        "other_values": [8, 9, 15, 21, 25, 27, 35, 45, 49, 55, 63, 65, 77, 81, 91, 99],
        "note": "Identical [2, 2, 2, 2] shapes.",
    },
    {
        "name": "zeros_negative_large",
        "self_shape": [1, 1, 2, 3],
        "self_values": [0.0, -0.0, 5, -7, 4096, 65504],
        "other_shape": [1, 1, 2, 3],
        "other_values": [0.0, 3, 0.0, -14, 1024, 32752],
        "note": "Zero, signed zero, negative and large finite float16 values.",
    },
    {
        "name": "singleton",
        "self_shape": [1, 1, 1, 1],
        "self_values": [42],
        "other_shape": [1, 1, 1, 1],
        "other_values": [30],
        "note": "Smallest legal rank-4 tensors.",
    },
    {
        "name": "fractional_truncation",
        "self_shape": [1, 1, 1, 4],
        "self_values": [1.5, 2.5, 0.5, 3.75],
        "other_shape": [1, 1, 1, 4],
        "other_values": [2.5, 2.5, 2.5, 2.5],
        "note": "Fractional magnitudes are truncated to integers by the contract.",
    },
    {
        "name": "asymmetric_broadcast",
        "self_shape": [1, 1, 1, 4],
        "self_values": [8, 12, 18, 20],
        "other_shape": [2, 3, 2, 1],
        "other_values": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        "note": "self broadcasts on every axis except the innermost axis.",
    },
]


def _numel(shape: Sequence[int]) -> int:
    result = 1
    for dim in shape:
        result *= int(dim)
    return result


def _pack_half_bits(bits: Sequence[int]) -> bytes:
    return struct.pack("<" + "H" * len(bits), *[int(value) & 0xFFFF for value in bits])


def _write_case(out_dir: Path, index: int, case: Dict[str, Any]) -> Dict[str, Any]:
    case_id = f"case_{index:03d}"
    self_shape = list(case["self_shape"])
    other_shape = list(case["other_shape"])
    self_values = list(case["self_values"])
    other_values = list(case["other_values"])

    if len(self_values) != _numel(self_shape):
        raise ValueError(f"{case_id}: self_values does not match self_shape")
    if len(other_values) != _numel(other_shape):
        raise ValueError(f"{case_id}: other_values does not match other_shape")

    self_bits = [float_to_fp16_bits(value) for value in self_values]
    other_bits = [float_to_fp16_bits(value) for value in other_values]
    output_shape, output_bits = gcd_tensor_bits(self_values, self_shape, other_values, other_shape)

    self_file = f"{case_id}_self.bin"
    other_file = f"{case_id}_other.bin"
    output_file = f"{case_id}_out.bin"
    expected_file = f"{case_id}_expected.bin"

    self_bytes = _pack_half_bits(self_bits)
    other_bytes = _pack_half_bits(other_bits)
    output_bytes = _pack_half_bits(output_bits)
    (out_dir / self_file).write_bytes(self_bytes)
    (out_dir / other_file).write_bytes(other_bytes)
    (out_dir / output_file).write_bytes(b"\x00" * len(output_bytes))
    (out_dir / expected_file).write_bytes(output_bytes)

    # Verify the on-disk expected values before reporting success.
    expected_on_disk = (out_dir / expected_file).read_bytes()
    if expected_on_disk != output_bytes:
        raise RuntimeError(f"{case_id}: expected output was not written correctly")

    return {
        "id": case_id,
        "name": case["name"],
        "note": case["note"],
        "dtype": "float16",
        "format": "ND",
        "endianness": "little",
        "self": {
            "shape": self_shape,
            "file": self_file,
            "numel": len(self_values),
            "values_preview": [fp16_bits_to_float(value) for value in self_bits[:8]],
        },
        "other": {
            "shape": other_shape,
            "file": other_file,
            "numel": len(other_values),
            "values_preview": [fp16_bits_to_float(value) for value in other_bits[:8]],
        },
        "out": {
            "shape": list(output_shape),
            "file": output_file,
            "expected_file": expected_file,
            "numel": len(output_bits),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate gcd123 float16 broadcast test cases")
    parser.add_argument("--out", required=True, help="Output directory for cases.json and .bin files")
    parser.add_argument("--force", action="store_true", help="Allow writing into a non-empty directory")
    args = parser.parse_args()

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()) and not args.force:
        print(f"error: output directory is not empty: {out_dir} (use --force)", file=sys.stderr)
        return 2

    case_entries = [_write_case(out_dir, index, case) for index, case in enumerate(CASES)]
    index_data = {
        "operator": "Gcd123",
        "kernel": "gcd123",
        "description": "Broadcast Gcd on rank-4 float16 ND tensors",
        "cases": case_entries,
    }
    (out_dir / "cases.json").write_text(
        json.dumps(index_data, indent=4, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"Generated {len(case_entries)} cases in {out_dir}")
    for entry in case_entries:
        print(f"  {entry['id']} {entry['name']}: {entry['self']['shape']} + "
              f"{entry['other']['shape']} -> {entry['out']['shape']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
