#!/usr/bin/env python3
"""比对 AddCustom 算子实际输出与期望输出。

用法示例:
    python3 verify_result.py --result ./data/result.bin --golden ./data/golden.bin
"""
import argparse
import os
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="比对 AddCustom 算子输出结果")
    parser.add_argument("--result", default="./data/result.bin", help="算子实际输出文件(float16 小端)")
    parser.add_argument("--golden", default="./data/golden.bin", help="期望输出文件(float16 小端)")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对误差容限, 默认 1e-3")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差容限, 默认 1e-3")
    args = parser.parse_args()

    if not os.path.exists(args.result):
        print(f"错误: 找不到实际输出文件 {args.result}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(args.golden):
        print(f"错误: 找不到期望输出文件 {args.golden}", file=sys.stderr)
        sys.exit(1)

    golden = np.fromfile(args.golden, dtype="<f2")
    result = np.fromfile(args.result, dtype="<f2")

    if golden.size != result.size:
        print(f"错误: 元素个数不一致, golden={golden.size}, result={result.size}", file=sys.stderr)
        sys.exit(1)

    max_diff = float(np.max(np.abs(result.astype(np.float32) - golden.astype(np.float32))))
    passed = np.allclose(result, golden, rtol=args.rtol, atol=args.atol, equal_nan=True)

    print(f"元素个数: {golden.size}")
    print(f"最大绝对误差: {max_diff:.6g}")
    if passed:
        print("PASS: 输出与期望结果一致")
        sys.exit(0)
    print("FAIL: 输出与期望结果不一致")
    sys.exit(1)


if __name__ == "__main__":
    main()
