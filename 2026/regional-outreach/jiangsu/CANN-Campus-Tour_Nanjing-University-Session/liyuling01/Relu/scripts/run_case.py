#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Relu 自定义算子结果比对脚本

对算子实际输出 output_y.bin 与参考输出 golden_y.bin 进行逐元素精度比对：
  1. 检查文件大小、数据类型一致；
  2. 逐元素比对，统计最大绝对误差与不匹配元素个数；
  3. 在容差范围内（默认 1e-3）判定验证通过。

用法（在算子执行验证目录下）：
  python3 run_case.py --output output_y.bin --golden golden_y.bin
"""
import argparse
import os
import sys

import numpy as np

DEFAULT_TOLERANCE = 1e-3


def verify(output_path, golden_path, tolerance):
    if not os.path.exists(output_path):
        print(f"[FAIL] 算子输出文件不存在: {output_path}")
        return 1
    if not os.path.exists(golden_path):
        print(f"[FAIL] Golden 数据文件不存在: {golden_path}")
        return 1

    output_y = np.fromfile(output_path, dtype=np.float16)
    golden_y = np.fromfile(golden_path, dtype=np.float16)

    if output_y.size != golden_y.size:
        print(f"[FAIL] 元素个数不一致: output={output_y.size}, golden={golden_y.size}")
        return 1

    diff = np.abs(output_y.astype(np.float32) - golden_y.astype(np.float32))
    max_diff = float(diff.max()) if diff.size else 0.0
    mismatch = int(np.count_nonzero(diff > tolerance))

    print(f"md5sum:")
    print(f"  golden  : {golden_y.size} elements")
    print(f"  output  : {output_y.size} elements")
    print(f"  容差     : {tolerance}")
    print(f"  最大误差 : {max_diff:.6f}")
    print(f"  不匹配数 : {mismatch}")

    if mismatch == 0:
        print("[PASS] Relu 算子精度比对通过")
        return 0
    print("[FAIL] Relu 算子精度比对未通过")
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Relu 算子结果精度比对")
    parser.add_argument("--output", type=str, default="output_y.bin", help="算子实际输出 bin 文件")
    parser.add_argument("--golden", type=str, default="golden_y.bin", help="参考输出 golden bin 文件")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE, help="精度容差")
    args = parser.parse_args()
    sys.exit(verify(args.output, args.golden, args.tolerance))
