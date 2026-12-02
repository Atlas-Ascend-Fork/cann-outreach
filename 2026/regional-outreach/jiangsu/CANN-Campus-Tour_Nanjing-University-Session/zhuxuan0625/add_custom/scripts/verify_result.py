#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子结果校验脚本
对比算子输出 z.bin 与参考结果 golden.bin，float16 精度容差内一致则 PASS。
用法:
    python3 verify_result.py --golden ./data/golden.bin --result ./data/z.bin
"""
import argparse
import sys

import numpy as np

RTOL = 1e-3
ATOL = 1e-3


def main():
    parser = argparse.ArgumentParser(description="add_custom result verifier")
    parser.add_argument("--golden", type=str, required=True,
                        help="参考结果文件 golden.bin")
    parser.add_argument("--result", type=str, required=True,
                        help="算子输出文件 z.bin")
    args = parser.parse_args()

    golden = np.fromfile(args.golden, dtype=np.float16)
    result = np.fromfile(args.result, dtype=np.float16)

    if golden.size != result.size:
        print("FAIL: 元素个数不一致 golden={} result={}".format(
            golden.size, result.size))
        sys.exit(1)

    diff = np.abs(golden.astype(np.float32) - result.astype(np.float32))
    tol = ATOL + RTOL * np.abs(golden.astype(np.float32))
    mismatch = diff > tol
    err_cnt = int(np.count_nonzero(mismatch))

    if err_cnt == 0:
        print("PASS: {} 个元素全部一致".format(golden.size))
    else:
        idx = np.argmax(mismatch)
        print("FAIL: {} 个元素不一致（共 {} 个），首处下标 {} golden={} result={}".format(
            err_cnt, golden.size, idx, golden[idx], result[idx]))
        sys.exit(1)


if __name__ == "__main__":
    main()
