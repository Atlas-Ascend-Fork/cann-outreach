#!/usr/bin/env python3
"""生成 InplaceRsqrt 算子的 float16 输入与 golden 结果。

说明：rsqrt 要求输入为正数，这里取 1..16 的整数（half 可精确表示）。
用法: python3 gen_data.py [N4] [N3] [N2] [N1]
输出: input.bin, golden.bin（当前目录）
"""
import math
import struct
import sys

N4 = int(sys.argv[1]) if len(sys.argv) > 1 else 2
N3 = int(sys.argv[2]) if len(sys.argv) > 2 else 4
N2 = int(sys.argv[3]) if len(sys.argv) > 3 else 8
N1 = int(sys.argv[4]) if len(sys.argv) > 4 else 128
TOTAL = N4 * N3 * N2 * N1


def float_to_half(value: float) -> int:
    """float -> IEEE754 half 比特（截断到 13 位尾数，本样例误差在 1 ulp 内）。"""
    if value == 0:
        return 0
    sign = 0x8000 if value < 0 else 0
    value = abs(value)
    if value >= 65504:
        return sign | 0x7C00
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    h_exp = exp - 127 + 15
    if h_exp <= 0:
        return sign
    if h_exp >= 31:
        return sign | 0x7C00
    return sign | (h_exp << 10) | (mant >> 13)


def half_to_float(h: int) -> float:
    sign = -1 if (h & 0x8000) else 1
    exp = (h >> 10) & 0x1F
    mant = h & 0x03FF
    if exp == 0:
        return sign * math.ldexp(mant, -24)
    if exp == 31:
        return math.inf if mant == 0 else math.nan
    return sign * math.ldexp(1.0 + mant / 1024.0, exp - 15)


def main():
    # x 取 1..16 的整数，half 精确表示，避免 0 与负数
    x_h = [float_to_half(float((i % 16) + 1)) for i in range(TOTAL)]
    with open("input.bin", "wb") as f:
        f.write(struct.pack("<%dH" % TOTAL, *x_h))

    # golden：rsqrt(x) = 1 / sqrt(x)
    golden_h = [float_to_half(1.0 / math.sqrt(half_to_float(h))) for h in x_h]
    with open("golden.bin", "wb") as f:
        f.write(struct.pack("<%dH" % TOTAL, *golden_h))

    print("[INFO] generated input.bin / golden.bin")
    print("[INFO] shape = [%d, %d, %d, %d], total = %d" % (N4, N3, N2, N1, TOTAL))


if __name__ == "__main__":
    main()
