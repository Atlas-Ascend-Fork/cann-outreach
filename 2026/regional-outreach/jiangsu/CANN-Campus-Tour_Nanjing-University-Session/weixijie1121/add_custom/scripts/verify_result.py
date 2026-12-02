#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 add_custom 算子输出结果。

将算子实际输出 output.bin 与 golden.bin 逐元素比较：
    - 全量元素误差 <= 容差（默认 1e-2，float16 精度）
    - 统计最大误差

用法:
    python3 verify_result.py --output output.bin --golden golden.bin [--tol 1e-2]

比较通过返回退出码 0，失败返回 1。
"""
import argparse
import os
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="add_custom result verifier")
    parser.add_argument("--output", required=True, help="算子实际输出 bin 文件 (float16)")
    parser.add_argument("--golden", required=True, help="期望结果 bin 文件 (float16)")
    parser.add_argument("--tol", type=float, default=1e-2, help="绝对误差容限，默认 1e-2")
    args = parser.parse_args()

    if not os.path.isfile(args.output):
        print("[ERROR] output file not found: %s" % args.output)
        return 1
    if not os.path.isfile(args.golden):
        print("[ERROR] golden file not found: %s" % args.golden)
        return 1

    out = np.fromfile(args.output, dtype=np.float16)
    golden = np.fromfile(args.golden, dtype=np.float16)

    if out.size != golden.size:
        print("[ERROR] size mismatch: output=%d, golden=%d" % (out.size, golden.size))
        return 1

    max_err = float(np.max(np.abs(out.astype(np.float32) - golden.astype(np.float32))))
    pass_count = int(np.count_nonzero(np.abs(out.astype(np.float32) - golden.astype(np.float32)) <= args.tol))
    is_pass = max_err <= args.tol

    print("elements : %d" % out.size)
    print("pass     : %d / %d (tol=%g)" % (pass_count, out.size, args.tol))
    print("max error: %g" % max_err)
    print("[INFO] verify %s" % ("PASSED" if is_pass else "FAILED"))
    return 0 if is_pass else 1


if __name__ == "__main__":
    sys.exit(main())
