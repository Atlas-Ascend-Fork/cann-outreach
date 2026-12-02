#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""比对 InplaceRsqrt 算子真机结果与 golden。

用法（输出文件名默认 output_self.bin，可用 --output 指定）：
    python verify_result.py --shape 2,3,16,32 --dir .
判定标准：float16 数据，绝对误差 <= 1e-3、相对误差 <= 1e-2 视为一致
（倒数平方根在 x 较小时结果较大，fp16 尾数只有 10 bit，相对误差按 1e-2 放宽）。
"""

import argparse
import os
import sys

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="InplaceRsqrt 算子结果校验")
    parser.add_argument("--shape", default="2,3,16,32", help="4 维 shape，如 2,3,16,32")
    parser.add_argument("--dir", default=".", help="bin 文件所在目录")
    parser.add_argument("--golden", default="golden_self.bin", help="期望结果文件名")
    parser.add_argument("--output", default="output_self.bin", help="真机结果文件名")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差阈值")
    parser.add_argument("--rtol", type=float, default=1e-2, help="相对误差阈值")
    args = parser.parse_args()

    shape = [int(v) for v in args.shape.split(",")]
    count = int(np.prod(shape))

    golden_path = os.path.join(args.dir, args.golden)
    output_path = os.path.join(args.dir, args.output)
    for path in (golden_path, output_path):
        if not os.path.exists(path):
            print(f"[FAIL] 文件不存在：{path}")
            return 1

    golden = np.fromfile(golden_path, dtype=np.float16)
    output = np.fromfile(output_path, dtype=np.float16)
    if golden.size != count or output.size != count:
        print(f"[FAIL] 元素个数不符：期望 {count}，golden {golden.size}，output {output.size}")
        return 1

    golden = golden.astype(np.float32).reshape(shape)
    output = output.astype(np.float32).reshape(shape)

    diff = np.abs(golden - output)
    tol = args.atol + args.rtol * np.abs(golden)
    bad = diff > tol
    bad_count = int(np.count_nonzero(bad))

    print(f"shape        : {shape}")
    print(f"元素总数     : {count}")
    print(f"最大绝对误差 : {float(diff.max()):.6e}")
    print(f"平均绝对误差 : {float(diff.mean()):.6e}")
    print(f"超差元素数   : {bad_count}")

    if bad_count:
        idx = np.argwhere(bad)[:10]
        print("前 10 个超差位置（索引 / golden / output）：")
        for i in idx:
            key = tuple(int(v) for v in i)
            print(f"  {key}: {golden[key]:.6f} vs {output[key]:.6f}")
        print("[FAIL] InplaceRsqrt 结果校验不通过")
        return 1

    print("[PASS] InplaceRsqrt 结果校验通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
