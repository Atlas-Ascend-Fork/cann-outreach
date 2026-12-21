#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""比较 add_custom 的算子输出与 golden 输出。

两个文件都按小端 float16 裸数据读取；比较时先提升到 float32，
逐元素判断 |actual - golden| <= atol + rtol * |golden|。

示例：
    python3 scripts/verify_result.py data/output_z.bin data/golden_z.bin
    python3 scripts/verify_result.py data/output_z.bin data/golden_z.bin --shape 8 2048
退出码：0 表示 PASS，1 表示 FAIL。
"""
import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="验证 add_custom 输出（z = x + y）")
    parser.add_argument("output_bin", help="算子实际输出文件（小端 float16）")
    parser.add_argument("golden_bin", help="期望输出文件（小端 float16）")
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        default=None,
        metavar=("N2", "N1"),
        help="可选，校验元素个数是否等于 N2*N1",
    )
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对误差阈值")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差阈值")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_path = Path(args.output_bin)
    golden_path = Path(args.golden_bin)
    if not out_path.is_file() or not golden_path.is_file():
        print("FAIL: 输入文件不存在")
        return 1

    actual = np.fromfile(out_path, dtype="<f2")
    golden = np.fromfile(golden_path, dtype="<f2")
    if actual.size != golden.size:
        print(
            f"FAIL: 元素个数不一致 actual={actual.size} golden={golden.size}"
        )
        return 1
    if actual.size == 0:
        print("FAIL: 输出为空")
        return 1
    if args.shape is not None:
        expected = args.shape[0] * args.shape[1]
        if actual.size != expected:
            print(
                f"FAIL: shape={args.shape[0]}x{args.shape[1]} 应为 {expected} 个元素，"
                f"实际为 {actual.size}"
            )
            return 1

    actual_f32 = actual.astype(np.float32)
    golden_f32 = golden.astype(np.float32)
    close = np.isclose(
        actual_f32, golden_f32, rtol=args.rtol, atol=args.atol, equal_nan=True
    )
    mismatch = int((~close).sum())
    finite = np.isfinite(actual_f32) & np.isfinite(golden_f32)
    if finite.any():
        abs_diff = np.abs(actual_f32[finite] - golden_f32[finite])
        max_abs = float(abs_diff.max())
        safe_golden = np.maximum(np.abs(golden_f32[finite]), 1e-8)
        max_rel = float((abs_diff / safe_golden).max())
    else:
        max_abs = 0.0
        max_rel = 0.0

    print(f"elements={actual.size}, dtype=float16, rtol={args.rtol}, atol={args.atol}")
    print(f"max_abs_error={max_abs:.8f}, max_rel_error={max_rel:.8f}")
    if mismatch == 0 and np.isfinite(actual_f32).all():
        print(f"PASS: add_custom output matches golden ({actual.size}/{actual.size} elements)")
        return 0

    bad_indices = np.flatnonzero(~close)
    print(f"FAIL: {mismatch}/{actual.size} elements mismatch")
    for idx in bad_indices[:5]:
        print(
            f"  index={int(idx)} actual={float(actual_f32[idx])} "
            f"golden={float(golden_f32[idx])}"
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
