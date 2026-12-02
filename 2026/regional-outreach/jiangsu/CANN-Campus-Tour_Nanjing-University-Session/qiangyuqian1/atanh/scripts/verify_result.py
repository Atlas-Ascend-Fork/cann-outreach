#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 算子输出结果验证脚本
将算子输出 output_y.bin 与 NumPy 参考结果 np.arctanh(x) 按逐元素对比，
在 float16 精度容差内判定通过。
用法：python3 verify_result.py --input input_x.bin --output output_y.bin \
        --shape 4,3,2,2
"""
import argparse
import os
import numpy as np

# float16 逐元素绝对误差容差
RTOL = 1e-3
ATOL = 1e-3


def main():
    parser = argparse.ArgumentParser(description="Verify atanh output")
    parser.add_argument("--input", required=True, help="输入 input_x.bin 路径")
    parser.add_argument("--output", required=True, help="算子输出 output_y.bin 路径")
    parser.add_argument("--shape", default="4,3,2,2", help="4 维形状 N4,N3,N2,N1")
    args = parser.parse_args()

    shape = tuple(int(d) for d in args.shape.split(","))
    if len(shape) != 4:
        raise ValueError("形状必须为 4 维 [N4, N3, N2, N1]")

    x = np.fromfile(args.input, dtype=np.float16)
    y = np.fromfile(args.output, dtype=np.float16)
    if x.size != int(np.prod(shape)) or y.size != x.size:
        raise ValueError("数据长度与形状不匹配: x=%d, y=%d, shape=%s" %
                         (x.size, y.size, shape))

    x = x.reshape(shape)
    y = y.reshape(shape)

    ref = np.arctanh(x.astype(np.float32)).astype(np.float16)

    diff = np.abs(y.astype(np.float32) - ref.astype(np.float32))
    bad = diff > (ATOL + RTOL * np.abs(ref.astype(np.float32)))
    err_count = int(bad.sum())

    print("total elements : %d" % x.size)
    print("max abs diff   : %.6e" % diff.max())
    print("failed elements: %d" % err_count)

    if err_count == 0:
        print("[PASS] atanh 算子验证通过")
        return 0
    else:
        print("[FAIL] atanh 算子验证失败")
        return 1


if __name__ == "__main__":
    exit(main())
