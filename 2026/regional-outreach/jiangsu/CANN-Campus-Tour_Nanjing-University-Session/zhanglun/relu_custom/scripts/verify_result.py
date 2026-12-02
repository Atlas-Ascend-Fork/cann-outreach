#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Relu 算子结果验证脚本
将算子输出 output_y.bin 与期望输出 golden_y.bin 逐元素比对
用法：python3 verify_result.py [output_y.bin 路径] [golden_y.bin 路径]
缺省在脚本所在目录查找两个文件，容差为 1e-3
"""
import os
import sys
import numpy as np

RTOL = 1e-3
ATOL = 1e-3


def compare(output_path, golden_path):
    out = np.fromfile(output_path, dtype=np.float16)
    golden = np.fromfile(golden_path, dtype=np.float16)

    if out.size != golden.size:
        print("[FAIL] size mismatch: output={}, golden={}".format(out.size, golden.size))
        return 1

    if np.allclose(out, golden, rtol=RTOL, atol=ATOL):
        print("[PASS] all {} elements match (rtol={}, atol={})".format(out.size, RTOL, ATOL))
        return 0

    diff = np.abs(out.astype(np.float32) - golden.astype(np.float32))
    idx = int(np.argmax(diff))
    print("[FAIL] max abs diff {} at index {} (output={}, golden={})".format(
        diff[idx], idx, out[idx], golden[idx]))
    return 1


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    output_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(base, "output_y.bin")
    golden_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(base, "golden_y.bin")

    for p in (output_path, golden_path):
        if not os.path.exists(p):
            print("[FAIL] file not found: {}".format(p))
            sys.exit(1)

    sys.exit(compare(output_path, golden_path))


if __name__ == "__main__":
    main()
