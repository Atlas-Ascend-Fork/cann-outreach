#!/usr/bin/env python3
"""Generate deterministic float16 inputs, then check a binary operator result."""

import argparse
import io
import random
import struct
from pathlib import Path

HALF = struct.Struct("<e")


def generate(rows, cols, data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2024)
    buffers = [io.BytesIO() for _ in range(3)]
    for _ in range(rows * cols):
        x = rng.randint(-80, 80) / 8
        y = rng.randint(-80, 80) / 8
        for buffer, value in zip(buffers, (x, y, x + y)):
            buffer.write(HALF.pack(value))
    for name, buffer in zip(("x.bin", "y.bin", "golden.bin"), buffers):
        (data_dir / name).write_bytes(buffer.getvalue())
    print(f"Generated {rows} x {cols} float16 data in {data_dir}")


def check(out_file, data_dir):
    expected = (data_dir / "golden.bin").read_bytes()
    actual = out_file.read_bytes()
    if len(expected) % HALF.size or len(actual) != len(expected):
        print(f"FAIL: expected {len(expected)} bytes, got {len(actual)}")
        return 1
    for index, ((wanted,), (got,)) in enumerate(zip(HALF.iter_unpack(expected), HALF.iter_unpack(actual))):
        if wanted != got:
            print(f"FAIL at element {index}: expected {wanted}, got {got}")
            return 1
    print(f"PASS: {len(expected) // HALF.size} float16 elements match")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    gen_command = commands.add_parser("gen")
    gen_command.add_argument("--shape", nargs=2, type=int, default=(4, 256), metavar=("ROWS", "COLS"))
    check_command = commands.add_parser("check")
    check_command.add_argument("out_file", type=Path)
    for command in (gen_command, check_command):
        command.add_argument("--data-dir", type=Path, default=Path("build/test-data"))

    args = parser.parse_args()
    try:
        if args.action == "gen":
            rows, cols = args.shape
            if rows <= 0 or cols <= 0:
                gen_command.error("rows and columns must be positive")
            generate(rows, cols, args.data_dir)
            return 0
        return check(args.out_file, args.data_dir)
    except OSError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
