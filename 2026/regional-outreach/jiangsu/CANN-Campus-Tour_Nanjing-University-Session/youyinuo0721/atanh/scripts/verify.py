#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证 atanh 算子输出。

用法:
    python verify.py --input input.bin --output output.bin

从输入文件计算 float32 精度的参考结果，与算子输出（float16）逐元素比较。
"""
import argparse

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="verify atanh operator output")
    parser.add_argument("--input", default="input.bin", help="输入数据文件")
    parser.add_argument("--output", default="output.bin", help="算子输出数据文件")
    parser.add_argument("--rtol", type=float, default=1e-2, help="相对误差阈值")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差阈值")
    args = parser.parse_args()

    x = np.fromfile(args.input, dtype=np.float16).astype(np.float32)
    y = np.fromfile(args.output, dtype=np.float16)

    if x.size != y.size:
        print(f"[FAIL] 元素数不一致: input={x.size}, output={y.size}")
        return 1

    x_clipped = np.clip(x, -0.999999, 0.999999)
    ref = 0.5 * np.log((1.0 + x_clipped) / (1.0 - x_clipped))

    diff = np.abs(y.astype(np.float32) - ref)
    ok = np.allclose(y.astype(np.float32), ref, rtol=args.rtol, atol=args.atol)

    print(f"max |diff| = {diff.max():.6e}")
    print("[PASS] atanh 输出与参考结果一致" if ok
          else "[FAIL] atanh 输出与参考结果不一致")
    return 0 if ok else 1


if __name__ == "__main__":
    exit(main())
