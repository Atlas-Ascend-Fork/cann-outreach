#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 atanh 算子输出：与 numpy 参考实现逐元素对比。

用法:
    python3 verify_atanh.py <output_y.bin> [--input input_x.bin] \
        [--shape N4 N3 N2 N1] [--rtol 1e-2] [--atol 1e-3]

output_y.bin 为算子实际执行后写出的 float16 结果文件。
"""
import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="verify atanh output")
    parser.add_argument("output", nargs="?", default="output_y.bin",
                        help="operator output bin (float16)")
    parser.add_argument("--input", default="input_x.bin", help="input bin file")
    parser.add_argument("--shape", type=int, nargs=4, default=[4, 8, 16, 16])
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()

    x = np.fromfile(args.input, dtype=np.float16)
    y = np.fromfile(args.output, dtype=np.float16)
    num = int(np.prod(args.shape))
    if x.size != num:
        print("FAIL: input size {} != expected {}".format(x.size, num))
        return
    if y.size != num:
        print("FAIL: output size {} != expected {}".format(y.size, num))
        return

    xf = x.astype(np.float32)
    # 参考实现：0.5 * ln((1+x)/(1-x))
    ref = (0.5 * np.log((1.0 + xf) / (1.0 - xf))).astype(np.float16)

    err = np.abs(ref.astype(np.float32) - y.astype(np.float32))
    tol = args.atol + args.rtol * np.abs(ref.astype(np.float32))
    bad = np.where(err > tol)[0]
    if bad.size == 0:
        print("PASS: all {} elements match (rtol={}, atol={})".format(
            num, args.rtol, args.atol))
    else:
        print("FAIL: {} / {} elements mismatch".format(bad.size, num))
        for i in bad[:10]:
            print("  idx {}: ref={}, got={}".format(i, ref.flat[i], y.flat[i]))


if __name__ == "__main__":
    main()
