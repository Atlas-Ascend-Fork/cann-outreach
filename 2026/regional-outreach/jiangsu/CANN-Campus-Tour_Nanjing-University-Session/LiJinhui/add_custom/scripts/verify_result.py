#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 add_custom 算子输出：比较 result.bin 与 expected.bin。"""
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Verify add_custom result")
    parser.add_argument("--data-dir", default="data", help="测试数据目录")
    parser.add_argument("--result", default="data/result.bin", help="算子实际输出文件")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对误差容限")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差容限")
    args = parser.parse_args()

    expected_path = os.path.join(args.data_dir, "expected.bin")
    for p in (expected_path, args.result):
        if not os.path.exists(p):
            raise SystemExit(f"missing file: {p}")

    expected = np.fromfile(expected_path, dtype=np.float16)
    result = np.fromfile(args.result, dtype=np.float16)
    if expected.shape != result.shape:
        raise SystemExit(f"shape mismatch: expected {expected.shape}, got {result.shape}")

    ok = np.allclose(result, expected, rtol=args.rtol, atol=args.atol)
    if ok:
        print("PASS: result matches expected (z = x + y)")
    else:
        max_diff = np.max(np.abs(result.astype(np.float32) - expected.astype(np.float32)))
        print(f"FAIL: max abs diff = {max_diff}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
