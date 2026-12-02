#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py — atanh 算子结果精度对比

对比 output.bin（float16，算子输出）与 golden.bin（float32，真值），
输出 MAAE（最大绝对误差）/ MARE（最大相对误差）与误差最大的 5 个样本。
PASS 判据：MARE <= --rel-thr（默认 1e-3）且 MAAE <= --abs-thr（默认 5e-3）。

用法：
  python3 verify_result.py [--shape 2,3,4,5] [--out-dir build/data]
"""

import argparse
import os
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="atanh 算子精度对比")
    parser.add_argument("--shape", default="2,3,4,5", help="4 维 shape，逗号分隔（默认 2,3,4,5）")
    parser.add_argument("--out-dir", default=".", help="包含 output.bin / golden.bin 的目录")
    parser.add_argument("--rel-thr", type=float, default=1e-3, help="MARE 通过阈值（默认 1e-3）")
    parser.add_argument("--abs-thr", type=float, default=5e-3, help="MAAE 通过阈值（默认 5e-3）")
    args = parser.parse_args()

    shape = [int(x) for x in args.shape.split(",")]
    if len(shape) != 4 or any(s <= 0 for s in shape):
        raise SystemExit(f"[verify] 非法 shape: {shape}（需要 4 个正整数）")
    n = int(np.prod(shape))

    out_path = os.path.join(args.out_dir, "output.bin")
    gold_path = os.path.join(args.out_dir, "golden.bin")
    for p in (out_path, gold_path):
        if not os.path.exists(p):
            raise SystemExit(f"[verify] 文件不存在: {p}")

    out = np.fromfile(out_path, dtype=np.float16, count=n).astype(np.float64)
    golden = np.fromfile(gold_path, dtype=np.float32, count=n).astype(np.float64)
    if out.size != n or golden.size != n:
        raise SystemExit(f"[verify] 文件长度不符: out={out.size} golden={golden.size} 期望={n}")

    diff = np.abs(out - golden)
    # 相对误差（分母截断，避免 golden≈0 时放大有意义的绝对误差）
    rel = diff / np.maximum(np.abs(golden), 1e-6)

    if not (np.isfinite(diff).all() and np.isfinite(rel).all()):
        bad = int(np.where(~(np.isfinite(diff) & np.isfinite(rel)))[0][0])
        print(f"[verify] FAIL: 索引 {bad} 处出现非有限值 (out={out[bad]!r}, golden={golden[bad]!r})")
        return 1

    maae = float(diff.max())
    mare = float(rel.max())
    passed = (mare <= args.rel_thr) and (maae <= args.abs_thr)

    print(f"[verify] n={n} MAAE={maae:.6e} (阈值 {args.abs_thr:.1e})  "
          f"MARE={mare:.6e} (阈值 {args.rel_thr:.1e})")
    # 误差最大的 5 个样本（便于定位）
    for i in np.argsort(diff)[::-1][:5]:
        print(f"  [worst] idx={int(i)} out={out[i]:.6e} golden={golden[i]:.6e} abs_err={diff[i]:.6e}")
    print(f"[verify] {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
