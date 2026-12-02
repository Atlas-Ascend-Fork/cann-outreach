#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对比 atanh 算子的实际输出与标准输出（golden）。

用法:
    python3 verify_result.py <output_file> <golden_file> [相对误差阈值]

两个文件均为 float16 二进制，按元素逐一比较相对误差。
"""
import numpy as np
import sys


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    output_file = sys.argv[1]
    golden_file = sys.argv[2]
    rtol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-2

    out = np.fromfile(output_file, dtype=np.float16)
    golden = np.fromfile(golden_file, dtype=np.float16)
    if out.size != golden.size:
        print("元素个数不一致: output=%d, golden=%d" % (out.size, golden.size))
        sys.exit(1)

    out_f = out.astype(np.float32)
    golden_f = golden.astype(np.float32)
    denom = np.where(np.abs(golden_f) < 1e-6, 1.0, np.abs(golden_f))
    err = np.abs(out_f - golden_f) / denom
    max_err = err.max()
    mismatch = int((err > rtol).sum())

    print("元素总数: %d" % out.size)
    print("最大相对误差: %.6g" % max_err)
    print("超阈值(%g)元素数: %d" % (rtol, mismatch))
    if mismatch == 0:
        print("Test Pass")
    else:
        print("Test Failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
