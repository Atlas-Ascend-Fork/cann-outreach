#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_result.py — 校验 add_custom 算子的实际输出 z.bin 与期望结果 golden.bin

用法（在运行目录下，该目录应含算子输出的 z.bin 与 golden.bin）：
    python3 verify_result.py
"""
import numpy as np


def main():
    golden = np.fromfile("golden.bin", dtype=np.float16)
    actual = np.fromfile("z.bin", dtype=np.float16)
    if golden.size != actual.size:
        print(f"[ERROR] size mismatch: golden={golden.size}, actual={actual.size}")
        return 1
    if not np.array_equal(golden, actual):
        diff = np.abs(golden.astype(np.float32) - actual.astype(np.float32))
        max_diff = diff.max()
        print(f"[ERROR] result mismatch, max diff = {max_diff}")
        return 1
    print("[INFO] verify result: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
