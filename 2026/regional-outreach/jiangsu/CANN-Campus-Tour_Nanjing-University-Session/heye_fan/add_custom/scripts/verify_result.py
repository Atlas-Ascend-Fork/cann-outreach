#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子结果验证脚本
对比算子输出 result.bin 与期望结果 golden.bin，逐元素误差需小于容差。

用法：python3 verify_result.py [N2] [N1]
"""
import numpy as np
import os
import sys

def main():
    n2, n1 = 8, 2048
    if len(sys.argv) >= 3:
        n2, n1 = int(sys.argv[1]), int(sys.argv[2])

    script_dir = os.path.dirname(os.path.abspath(__file__))
    result_path = os.path.join(script_dir, "result.bin")
    golden_path = os.path.join(script_dir, "golden.bin")

    if not os.path.exists(result_path):
        print(f"[ERROR] result file not found: {result_path}")
        print("        请先运行算子并将输出保存为 scripts/result.bin")
        sys.exit(1)
    if not os.path.exists(golden_path):
        print(f"[ERROR] golden file not found: {golden_path}")
        print("        请先运行 gen_data.py 生成 golden.bin")
        sys.exit(1)

    result = np.fromfile(result_path, dtype=np.float16)
    golden = np.fromfile(golden_path, dtype=np.float16)

    if result.size != golden.size:
        print(f"[ERROR] size mismatch: result={result.size}, golden={golden.size}")
        sys.exit(1)

    # float16 精度容差
    diff = np.abs(result.astype(np.float32) - golden.astype(np.float32))
    tolerance = 1e-3

    if diff.max() <= tolerance:
        print(f"[PASS] max diff = {diff.max():.6e} <= {tolerance}")
        print("       add_custom 算子验证通过")
    else:
        print(f"[FAIL] max diff = {diff.max():.6e} > {tolerance}")
        print("       add_custom 算子验证未通过")
        sys.exit(1)

if __name__ == "__main__":
    main()
