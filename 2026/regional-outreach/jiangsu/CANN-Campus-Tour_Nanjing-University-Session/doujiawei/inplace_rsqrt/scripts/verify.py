#!/usr/bin/env python3
"""校验 InplaceRsqrt 算子输出与 golden 是否一致。

用法: python3 verify.py
输入: golden.bin, output.bin（当前目录）
"""
import math
import struct
import sys


def half_to_float(h: int) -> float:
    sign = -1 if (h & 0x8000) else 1
    exp = (h >> 10) & 0x1F
    mant = h & 0x03FF
    if exp == 0:
        return sign * math.ldexp(mant, -24)
    if exp == 31:
        return math.inf if mant == 0 else math.nan
    return sign * math.ldexp(1.0 + mant / 1024.0, exp - 15)


def read_bin(path):
    with open(path, "rb") as f:
        raw = f.read()
    return list(struct.unpack("<%dH" % (len(raw) // 2), raw))


def main():
    golden = read_bin("golden.bin")
    actual = read_bin("output.bin")
    if len(golden) != len(actual):
        print("[FAIL] size mismatch: golden=%d actual=%d" % (len(golden), len(actual)))
        return 1

    errors = 0
    max_err = 0.0
    for i, (g, a) in enumerate(zip(golden, actual)):
        gv, av = half_to_float(g), half_to_float(a)
        err = abs(av - gv)
        if err > max_err:
            max_err = err
        # half 的 rsqrt 结果有约 1~2 ULP 的固有误差，留 2e-3 相对容差
        if err > 2e-3 * max(1.0, abs(gv)):
            if errors < 5:
                print("[WARN] mismatch @%d: got %.6f, expected %.6f" % (i, av, gv))
            errors += 1

    if errors == 0:
        print("[PASS] verify: %d elements, max abs error %.6f" % (len(golden), max_err))
        return 0
    print("[FAIL] %d / %d elements mismatch, max abs error %.6f" % (errors, len(golden), max_err))
    return 1


if __name__ == "__main__":
    sys.exit(main())
