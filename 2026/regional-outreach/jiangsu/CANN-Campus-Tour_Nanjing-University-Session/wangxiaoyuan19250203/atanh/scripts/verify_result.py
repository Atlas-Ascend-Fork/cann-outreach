#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证算子输出：对比算子输出 result.bin 与参考输出 golden.bin。

用法：
    python3 verify_result.py <result.bin> <golden.bin> [shape，如 4,3,2,2]

逐元素比较相对误差，默认容差 1e-2（float16 精度）。
"""
import sys
import numpy as np


def main():
    if len(sys.argv) < 3:
        print("用法: verify_result.py <result.bin> <golden.bin> [shape]")
        sys.exit(1)
    result_path, golden_path = sys.argv[1], sys.argv[2]
    shape = tuple(int(s) for s in sys.argv[3].split(',')) if len(sys.argv) > 3 else None

    result = np.fromfile(result_path, dtype=np.float16)
    golden = np.fromfile(golden_path, dtype=np.float16)
    if shape:
        result = result.reshape(shape)
        golden = golden.reshape(shape)

    if result.size != golden.size:
        print(f"元素个数不一致: result={result.size}, golden={golden.size}")
        sys.exit(1)

    diff = np.abs(result.astype(np.float32) - golden.astype(np.float32))
    denom = np.maximum(np.abs(golden.astype(np.float32)), 1e-6)
    max_rel_err = float(np.max(diff / denom))
    print(f"最大相对误差: {max_rel_err:.6e}")

    if max_rel_err < 1e-2:
        print("PASS: 算子输出与参考结果一致")
        sys.exit(0)
    else:
        print("FAIL: 算子输出与参考结果偏差过大")
        sys.exit(1)


if __name__ == "__main__":
    main()
