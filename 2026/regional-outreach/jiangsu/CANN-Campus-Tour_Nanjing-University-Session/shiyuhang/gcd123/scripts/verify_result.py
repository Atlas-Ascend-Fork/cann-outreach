#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
校验 gcd123 算子实际输出：
将 out.bin 与期望输出 expected.bin（由 gen_data.py 生成）逐元素比对。

用法:
  python3 verify_result.py --out out.bin --expected expected.bin
"""
import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="gcd123 result verifier")
    parser.add_argument("--out", default="out.bin", help="算子实际输出文件")
    parser.add_argument("--expected", default="expected.bin", help="期望输出文件")
    parser.add_argument("--tol", type=float, default=1e-3, help="允许误差")
    args = parser.parse_args()

    for path in (args.out, args.expected):
        if not os.path.exists(path):
            raise FileNotFoundError("文件不存在: %s" % path)

    out = np.fromfile(args.out, dtype=np.float16)
    expected = np.fromfile(args.expected, dtype=np.float16)

    if out.size != expected.size:
        raise ValueError("元素数不一致: out=%d, expected=%d" % (out.size, expected.size))

    diff = np.abs(out.astype(np.float32) - expected.astype(np.float32))
    num_bad = int(np.count_nonzero(diff > args.tol))
    if num_bad == 0:
        print("[PASS] gcd123 输出与期望一致，共 %d 个元素" % out.size)
    else:
        print("[FAIL] 有 %d/%d 个元素不一致（允许误差 %g）" % (num_bad, out.size, args.tol))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
