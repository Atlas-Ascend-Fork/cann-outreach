#!/usr/bin/env python3
"""Generate little-endian float16 inputs and the rounded add_custom reference."""

import struct
from pathlib import Path

ROWS = 8
COLS = 128
TOTAL_LENGTH = ROWS * COLS
HALF = struct.Struct("<e")


def main():
    data = Path("data")
    data.mkdir(exist_ok=True)
    with (data / "x.bin").open("wb") as x_file, (data / "y.bin").open("wb") as y_file, (
        data / "golden.bin"
    ).open("wb") as golden_file:
        for i in range(TOTAL_LENGTH):
            x = HALF.pack(i / 100.0)
            y = HALF.pack(i % 9 / 7.0)
            x_file.write(x)
            y_file.write(y)
            golden_file.write(HALF.pack(HALF.unpack(x)[0] + HALF.unpack(y)[0]))
    print(f"Generated {ROWS} x {COLS} float16 inputs and reference in {data}")


if __name__ == "__main__":
    main()
