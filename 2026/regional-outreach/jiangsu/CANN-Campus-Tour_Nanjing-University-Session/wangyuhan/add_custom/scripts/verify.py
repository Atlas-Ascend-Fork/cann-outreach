#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子结果验证脚本

作用：
  把算子输出的 bin 文件与 gen_data.py 生成的 golden 结果逐元素比对。
  float16 有精度误差，采用相对误差 + 绝对误差双阈值的判定标准。

用法：
  python3 verify.py --output ./data/output_z.bin --golden ./data/golden_z.bin
"""
import argparse
import os
import sys

import numpy as np


def load_bin(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"文件不存在：{path}")
    return np.fromfile(path, dtype=np.float16)


def main():
    parser = argparse.ArgumentParser(description="验证 add_custom 算子输出")
    parser.add_argument("--output", type=str, required=True, help="算子实际输出 bin")
    parser.add_argument("--golden", type=str, required=True, help="参考结果 bin")
    parser.add_argument("--rtol", type=float, default=1e-2, help="相对误差阈值")
    parser.add_argument("--atol", type=float, default=1e-2, help="绝对误差阈值")
    args = parser.parse_args()

    out = load_bin(args.output).astype(np.float32)
    golden = load_bin(args.golden).astype(np.float32)

    if out.size != golden.size:
        print(f"[FAIL] 元素个数不一致：输出 {out.size}，参考 {golden.size}")
        sys.exit(1)

    diff = np.abs(out - golden)
    tol = args.atol + args.rtol * np.abs(golden)
    bad = diff > tol

    max_diff = float(diff.max()) if diff.size else 0.0
    print("=" * 50)
    print(f"元素总数        : {out.size}")
    print(f"最大绝对误差    : {max_diff:.6f}")
    print(f"超阈值元素个数  : {int(bad.sum())}")

    if bad.sum() > 0:
        idx = np.where(bad)[0][:10]
        print("[FAIL] 以下位置不满足精度要求（最多列 10 个）：")
        for i in idx:
            print(f"  index={i:<8} out={out[i]:<12.6f} golden={golden[i]:<12.6f}")
        print("=" * 50)
        sys.exit(1)

    print("[PASS] 算子输出与参考结果在误差范围内一致")
    print("=" * 50)


if __name__ == "__main__":
    main()
