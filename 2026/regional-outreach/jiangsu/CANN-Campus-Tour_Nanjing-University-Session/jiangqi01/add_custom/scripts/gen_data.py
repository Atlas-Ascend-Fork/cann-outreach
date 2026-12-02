#!/usr/bin/env python3
"""生成 add_custom 算子的 float16 输入与 golden 结果。

用法: python3 gen_data.py [N2] [N1]
输出: input_x.bin, input_y.bin, golden_z.bin（当前目录）
"""
import math
import struct
import sys

N2 = int(sys.argv[1]) if len(sys.argv) > 1 else 64
N1 = int(sys.argv[2]) if len(sys.argv) > 2 else 128
TOTAL = N2 * N1


def to_half(value: float) -> int:
    """float -> IEEE754 half 比特（仅处理本样例所需的普通数值）。"""
    if value == 0:
        return 0
    sign = 0x8000 if value < 0 else 0
    value = abs(value)
    if value >= 65504:
        return sign | 0x7C00
    # 用 float32 比特提取指数与尾数，再舍入到 half
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    h_exp = exp - 127 + 15
    if h_exp <= 0:
        return sign
    if h_exp >= 31:
        return sign | 0x7C00
    h_mant = mant >> 13
    return sign | (h_exp << 10) | h_mant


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
    # 输入数据：小整数，便于 half 精确表示
    x = [float((i % 20) - 10) for i in range(TOTAL)]
    y = [float(((i * 3) % 20) - 10) for i in range(TOTAL)]
    x_h = [to_half(v) for v in x]
    y_h = [to_half(v) for v in y]

    with open("input_x.bin", "wb") as f:
        f.write(struct.pack("<%dH" % TOTAL, *x_h))
    with open("input_y.bin", "wb") as f:
        f.write(struct.pack("<%dH" % TOTAL, *y_h))

    # golden：half 精度的加法结果
    golden = [to_half(half_to_float(a) + half_to_float(b)) for a, b in zip(x_h, y_h)]
    with open("golden_z.bin", "wb") as f:
        f.write(struct.pack("<%dH" % TOTAL, *golden))

    print("[INFO] generated input_x.bin / input_y.bin / golden_z.bin")
    print("[INFO] shape = [%d, %d], total = %d" % (N2, N1, TOTAL))


if __name__ == "__main__":
    main()
