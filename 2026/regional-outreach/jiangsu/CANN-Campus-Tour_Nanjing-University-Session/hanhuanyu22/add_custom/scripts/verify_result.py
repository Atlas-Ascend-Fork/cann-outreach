#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本
用法：
    python3 scripts/verify_result.py --data_dir ./output/result
说明：
    比对 add_custom 算子输出 z 与参考实现 z_ref = x + y 的相对误差。
    输入文件 x.bin / y.bin / z.bin 均为 float16 二进制数据，
    由执行脚本在运行算子前生成，运行后由本脚本校验。
"""
import argparse
import os
import sys

import numpy as np


def load_bin(path, dtype=np.float16):
    if not os.path.exists(path):
        print(f"[ERROR] file not found: {path}")
        sys.exit(1)
    return np.fromfile(path, dtype=dtype)


def main():
    parser = argparse.ArgumentParser(description="verify add_custom result")
    parser.add_argument("--data_dir", default="./output/result",
                        help="directory containing x.bin, y.bin, z.bin")
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()

    data_dir = args.data_dir
    x = load_bin(os.path.join(data_dir, "x.bin"))
    y = load_bin(os.path.join(data_dir, "y.bin"))
    z = load_bin(os.path.join(data_dir, "z.bin"))

    if not (len(x) == len(y) == len(z)):
        print(f"[ERROR] element count mismatch: x={len(x)}, y={len(y)}, z={len(z)}")
        sys.exit(1)

    z_ref = x + y
    diff = np.abs(z.astype(np.float32) - z_ref.astype(np.float32))
    denom = np.abs(z_ref.astype(np.float32)) + 1e-6
    max_rel_err = float(np.max(diff / denom))
    ok = np.allclose(z, z_ref, rtol=args.rtol, atol=args.atol)

    print(f"elements      : {len(z)}")
    print(f"max rel error : {max_rel_err:.6e}")
    if ok:
        print("[PASS] add_custom result matches reference (z = x + y)")
        sys.exit(0)
    else:
        print("[FAIL] add_custom result mismatch")
        sys.exit(1)


if __name__ == "__main__":
    main()
