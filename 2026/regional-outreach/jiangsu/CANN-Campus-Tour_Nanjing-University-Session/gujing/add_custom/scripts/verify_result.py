#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 算子输出校验脚本。

把算子实际输出 output_z.bin 与 CPU 金标准 golden_z.bin 逐元素比对，
支持绝对/相对误差双阈值（|actual - golden| <= atol + rtol * |golden|）。

用法：
    python3 scripts/verify_result.py --out ./output
    python3 scripts/verify_result.py --actual output/output_z.bin --golden output/golden_z.bin \
        --length 32768 --atol 1e-3 --rtol 1e-3

退出码：
    0  校验通过
    1  校验失败（存在超差元素）
    2  文件缺失或参数错误
"""

import argparse
import os
import struct
import sys


def read_half(path: str):
    """读取 float16 二进制文件，返回 Python float 列表。"""
    with open(path, "rb") as fp:
        raw = fp.read()
    if len(raw) % 2 != 0:
        raise ValueError("文件长度不是 2 的倍数，可能不是 float16 数据：{}".format(path))
    count = len(raw) // 2
    # 'e' 为 IEEE 754 半精度格式（Python 3.6+），直接由 struct 解码
    return list(struct.unpack("<{}e".format(count), raw))


def main() -> int:
    parser = argparse.ArgumentParser(description="verify add_custom output")
    parser.add_argument("--out", type=str, default="./output", help="数据目录，默认 ./output")
    parser.add_argument("--actual", type=str, default=None, help="实际输出文件，默认为 <out>/output_z.bin")
    parser.add_argument("--golden", type=str, default=None, help="金标准文件，默认为 <out>/golden_z.bin")
    parser.add_argument("--length", type=int, default=0, help="参与比对的元素个数，0 表示取较短文件全长")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差阈值，默认 1e-3")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对误差阈值，默认 1e-3")
    parser.add_argument("--max-print", type=int, default=10, help="最多打印多少条超差明细，默认 10")
    args = parser.parse_args()

    actual_path = args.actual or os.path.join(args.out, "output_z.bin")
    golden_path = args.golden or os.path.join(args.out, "golden_z.bin")

    for path in (actual_path, golden_path):
        if not os.path.isfile(path):
            print("[ERROR] 文件不存在：{}".format(path), file=sys.stderr)
            return 2

    actual = read_half(actual_path)
    golden = read_half(golden_path)

    length = args.length if args.length > 0 else min(len(actual), len(golden))
    if length > len(actual) or length > len(golden):
        print("[ERROR] length={} 超出数据长度 actual={} golden={}".format(length, len(actual), len(golden)),
              file=sys.stderr)
        return 2

    max_abs_err = 0.0
    max_rel_err = 0.0
    max_err_index = -1
    fail_count = 0
    details = []

    for i in range(length):
        a = actual[i]
        g = golden[i]
        err = abs(a - g)
        tol = args.atol + args.rtol * abs(g)
        if err > max_abs_err:
            max_abs_err = err
            max_err_index = i
        if abs(g) > 1e-6:
            max_rel_err = max(max_rel_err, err / abs(g))
        if err > tol:
            fail_count += 1
            if len(details) < args.max_print:
                details.append((i, g, a, err, tol))

    print("[INFO] actual  : {}".format(os.path.abspath(actual_path)))
    print("[INFO] golden  : {}".format(os.path.abspath(golden_path)))
    print("[INFO] compare {} / {} elements".format(length, min(len(actual), len(golden))))
    print("[INFO] atol={:.6g}, rtol={:.6g}".format(args.atol, args.rtol))
    print("[INFO] max abs error = {:.6g} at index {}".format(max_abs_err, max_err_index))
    print("[INFO] max rel error = {:.6g}".format(max_rel_err))
    print("[INFO] mismatched elements = {} / {}".format(fail_count, length))

    if fail_count:
        print("[DETAIL] index        golden        actual           error       tolerance")
        for idx, g, a, err, tol in details:
            print("         {:8d}  {:12.6f}  {:12.6f}  {:12.6g}  {:12.6g}".format(idx, g, a, err, tol))
        print("[FAILED] add_custom result verification failed")
        return 1

    print("[SUCCESS] add_custom result verification passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
