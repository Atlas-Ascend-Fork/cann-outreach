#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py —— add_custom 算子输出精度对比脚本

对比算子实际输出 z 与 golden 数据 z_gold（均为 float16 little-endian），
支持绝对误差 / 相对误差 / 按位模式三种校验方式，全部通过才报 PASS。

用法：
    python scripts/verify_result.py --z z.bin --gold z_gold.bin
    python scripts/verify_result.py --z z.bin --gold z_gold.bin \
        --atol 1e-3 --rtol 1e-3 --shape 8 2048
"""
import argparse
import os
import sys

try:
    import numpy as np
except ImportError:
    sys.exit("ERROR: 需要依赖 numpy，请先安装：pip install numpy")


def parse_args():
    parser = argparse.ArgumentParser(description="add_custom 输出精度对比")
    parser.add_argument("--z", type=str, required=True, help="算子实际输出 z.bin 路径")
    parser.add_argument("--gold", type=str, required=True, help="golden 数据 z_gold.bin 路径")
    parser.add_argument("--shape", type=int, nargs=2, metavar=("N2", "N1"),
                        default=None, help="可选，校验元素个数是否匹配 [N2, N1]")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差容限")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对误差容限")
    return parser.parse_args()


def load(path):
    if not os.path.exists(path):
        sys.exit(f"ERROR: 文件不存在：{path}")
    return np.fromfile(path, dtype=np.float16)


def main():
    args = parse_args()
    z = load(args.z)
    gold = load(args.gold)

    if args.shape:
        expect = args.shape[0] * args.shape[1]
        if z.size != expect or gold.size != expect:
            sys.exit(f"FAIL: 元素个数不符（期望 {expect}，z={z.size}，gold={gold.size}）")
    if z.size != gold.size:
        sys.exit(f"FAIL: 元素个数不一致：z={z.size}，gold={gold.size}")

    diff = np.abs(z.astype(np.float32) - gold.astype(np.float32))
    ref = np.abs(gold.astype(np.float32))

    # 1) NaN/Inf 检查
    if np.isnan(z).any() or np.isinf(z).any():
        bad = int(np.isnan(z).sum() + np.isinf(z).sum())
        sys.exit(f"FAIL: 输出中含 NaN/Inf 共 {bad} 个元素")

    # 2) 完全相等（按位）直接通过
    if np.array_equal(z, gold):
        print(f"PASS: 输出与 golden 完全一致（{z.size} 个元素）")
        return

    # 3) 逐元素相对/绝对误差：|z - gold| <= atol + rtol * |gold|
    ok = diff <= (args.atol + args.rtol * ref)
    if ok.all():
        print(f"PASS: 误差在容限内（atol={args.atol}, rtol={args.rtol}，{z.size} 个元素，"
              f"最大绝对误差 {diff.max():.6g}）")
        return

    # 4) 失败：打印前几个失配点便于定位
    bad_idx = np.where(~ok)[0][:10]
    print(f"FAIL: 共 {int((~ok).sum())} / {z.size} 个元素超差，前几个失配点：")
    for i in bad_idx:
        print(f"  [{i}] z = {z[i]:.6g}, gold = {gold[i]:.6g}, diff = {diff[i]:.6g}")
    sys.exit(1)


if __name__ == "__main__":
    main()
