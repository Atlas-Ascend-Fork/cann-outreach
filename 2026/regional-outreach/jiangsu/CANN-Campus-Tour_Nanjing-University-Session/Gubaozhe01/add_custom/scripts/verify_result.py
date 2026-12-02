#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证 add_custom 算子输出结果 z 与期望结果 z = x + y 的一致性。
用法: python3 verify_result.py [data_dir] [shape]
"""
import sys
import numpy as np


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    shape = (8, 8192)
    if len(sys.argv) > 2:
        parts = sys.argv[2].strip("[]").replace(",", " ").split()
        shape = tuple(int(p) for p in parts)

    try:
        x = np.fromfile(f"{data_dir}/x.bin", dtype=np.float16)
        y = np.fromfile(f"{data_dir}/y.bin", dtype=np.float16)
        z = np.fromfile(f"{data_dir}/z.bin", dtype=np.float16)
    except FileNotFoundError as e:
        print(f"[ERROR] 缺少数据文件: {e}")
        sys.exit(1)

    if x.size != y.size or x.size != z.size or x.size != np.prod(shape):
        print(f"[ERROR] 数据长度不一致: x={x.size}, y={y.size}, z={z.size}, 期望 {np.prod(shape)}")
        sys.exit(1)

    x, y, z = (a.reshape(shape) for a in (x, y, z))
    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    if np.array_equal(z, golden):
        print("[INFO] 验证通过：z 与 x + y 完全一致")
    else:
        diff = np.abs(z.astype(np.float32) - golden.astype(np.float32))
        max_diff = diff.max()
        print(f"[ERROR] 验证失败：最大误差 {max_diff}")
        sys.exit(1)


if __name__ == "__main__":
    main()
