#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 算子的参考值核对脚本（纯 numpy，无需 CANN 环境）。

功能:
  - 按目标 shape 生成 float16 输入 x、y（或用 --x/--y 指定输入文件）;
  - 计算参考输出 z_ref = x + y（模拟设备上 float16 逐元素加法）;
  - 若提供 --out（设备实际输出，.npy 或 .bin float16），则逐元素比对，
    给出 max/avg 误差与 pass/fail。

用法:
  # 仅生成并打印参考值
  python reference_check.py --shape 8 2048

  # 生成参考值并保存为 .npy
  python reference_check.py --shape 8 2048 --save-ref z_ref.npy

  # 与设备实际输出比对（x/y/out 支持 .npy 或 float16 原始 .bin）
  python reference_check.py --shape 8 2048 --x x.npy --y y.npy --out z.npy
"""
import argparse

import numpy as np


def load_npy_or_bin(path, dtype, shape):
    """加载 .npy 或 float16 原始 .bin 文件，并 reshape 到目标 shape。"""
    if path.endswith(".npy"):
        arr = np.load(path)
    else:
        arr = np.fromfile(path, dtype=dtype)
    return arr.reshape(shape)


def main():
    parser = argparse.ArgumentParser(description="add_custom 参考值核对（z = x + y）")
    parser.add_argument("--shape", type=int, nargs=2, default=[8, 2048],
                        help="输入/输出张量 shape [N2 N1]，默认 8 2048（totalLength=16384）")
    parser.add_argument("--x", help="输入 x 文件（.npy 或 float16 .bin）")
    parser.add_argument("--y", help="输入 y 文件（.npy 或 float16 .bin）")
    parser.add_argument("--out", help="设备实际输出 z 文件（.npy 或 float16 .bin），用于比对")
    parser.add_argument("--save-ref", help="将参考值 z_ref 保存到该 .npy 文件")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（未指定 x/y 时生效）")
    args = parser.parse_args()

    shape = tuple(args.shape)
    count = int(np.prod(shape))

    # 读取或生成输入
    if args.x and args.y:
        x = load_npy_or_bin(args.x, np.float16, shape)
        y = load_npy_or_bin(args.y, np.float16, shape)
    else:
        rng = np.random.default_rng(args.seed)
        x = rng.integers(0, 100, size=shape).astype(np.float16)
        y = rng.integers(0, 100, size=shape).astype(np.float16)

    # 参考输出：用 float32 计算后转回 float16，逼近设备上 float16 加法的结果
    z_ref = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    print(f"[ref] shape={shape}, totalLength={count}")
    print(f"[ref] x[:5]={x.reshape(-1)[:5]}")
    print(f"[ref] y[:5]={y.reshape(-1)[:5]}")
    print(f"[ref] z_ref[:5]={z_ref.reshape(-1)[:5]}")

    if args.save_ref:
        np.save(args.save_ref, z_ref)
        print(f"[ref] 参考值已保存到 {args.save_ref}")

    # 与设备实际输出比对
    if args.out:
        z = load_npy_or_bin(args.out, np.float16, shape)
        err = z.astype(np.float32) - z_ref.astype(np.float32)
        max_err = float(np.max(np.abs(err)))
        avg_err = float(np.mean(np.abs(err)))
        eps = 1e-2  # float16 精度容差
        ok = max_err <= eps
        print(f"[check] max_err={max_err:.6f}, avg_err={avg_err:.6f}, eps={eps}")
        print("check pass" if ok else "check fail")
        raise SystemExit(0 if ok else 1)

    print("[check] 未提供 --out，仅输出参考值。")


if __name__ == "__main__":
    main()
