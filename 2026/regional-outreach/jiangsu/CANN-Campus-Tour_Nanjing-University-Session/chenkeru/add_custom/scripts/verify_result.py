#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py — add_custom 结果独立复核（辅助脚本）

读取 NPU 输出 z.bin 与 golden 文件 golden_z.bin（均为 little-endian float16 裸数据），
计算 MERE（最大绝对误差）/ MARE（最大相对误差）并与阈值比较，给出 PASS/FAIL。

用法：
    python3 verify_result.py Z_BIN GOLDEN_BIN [--shape N2 N1] [--mere 1e-3] [--mare 1e-2]
退出码：0 = PASS，1 = FAIL
"""

import argparse

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="复核 add_custom 结果")
    parser.add_argument("z_bin", help="NPU 输出文件（小端 float16 裸数据）")
    parser.add_argument("golden_bin", help="golden 文件（小端 float16 裸数据）")
    parser.add_argument("--shape", nargs=2, type=int, default=[8, 2048],
                        metavar=("N2", "N1"), help="张量形状（仅用于展示与长度校验，默认 8 2048）")
    parser.add_argument("--mere", type=float, default=1e-3, help="MERE 阈值（默认 1e-3，约 2^-10）")
    parser.add_argument("--mare", type=float, default=1e-2, help="MARE 阈值（默认 1e-2，约 10*2^-10）")
    args = parser.parse_args()

    z = np.fromfile(args.z_bin, dtype=np.float16)
    golden = np.fromfile(args.golden_bin, dtype=np.float16)
    if z.shape[0] != golden.shape[0]:
        print(f"[verify] FAIL: 长度不一致 z={z.shape[0]} golden={golden.shape[0]}")
        raise SystemExit(1)

    n = z.shape[0]
    expected = args.shape[0] * args.shape[1]
    if n != expected:
        print(f"[verify] WARN: 长度 {n} != shape {args.shape} 乘积 {expected}，按实际长度继续")

    # 用 float64 做误差统计，避免 float16 相减引入额外误差
    za = z.astype(np.float64)
    ga = golden.astype(np.float64)
    diff = np.abs(za - ga)
    mere = float(diff.max()) if n else 0.0
    denom = np.maximum(np.abs(ga), 1e-12)
    mare = float((diff / denom).max()) if n else 0.0
    mismatch = int((z != golden).sum())

    ok = mere < args.mere and mare < args.mare
    print(f"[verify] shape={args.shape} dtype=float16 elements={n}")
    print(f"[verify] MERE={mere:.8f} (threshold {args.mere:g}), "
          f"MARE={mare:.8f} (threshold {args.mare:g}), 逐元素不一致={mismatch}/{n}")
    print(f"[verify] {'PASS' if ok else 'FAIL'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
