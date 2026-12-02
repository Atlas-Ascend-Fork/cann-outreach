#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py —— Atanh 算子结果校验脚本（numpy 参考实现，独立于 msopst）

功能：
  1. gen   ：生成测试输入数据（x.bin，raw 二进制，无文件头）
  2. check ：读取算子输出与输入，按 y = atanh(x) 计算参考结果并逐元素比对

用法：
  # 生成输入（shape 为 4 维，例如 8 16 32 64；取值范围需落在 (-1, 1) 内）
  python3 scripts/verify_result.py gen --shape 8 16 32 64 --outdir ./data

  # 校验结果（bin 文件由 msopst 结果目录或自定义驱动产生）
  python3 scripts/verify_result.py check --x ./data/x.bin --out ./data/y.bin \
      --shape 8 16 32 64

容差说明：
  atanh 在 x 接近 ±1 时结果迅速增大（量级可达 10 以上），在 x 接近 0 时结果极小，
  因此采用 "绝对误差 + 相对误差" 双判据：两者同时超限才判为超差。
  非有限值（±inf / NaN）单独比对，避免 NaN 参与数值比较。

退出码：0 表示结果在容差内一致，1 表示存在超差元素或文件异常。
"""

import argparse
import os
import sys

import numpy as np

DTYPE_MAP = {
    "float16": np.float16,
    "float32": np.float32,
}


def parse_shape(shape_list):
    return tuple(int(v) for v in shape_list)


def load_bin(path, shape, dtype):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"文件不存在: {path}")
    data = np.fromfile(path, dtype=dtype)
    expect = int(np.prod(shape))
    if data.size != expect:
        raise ValueError(f"{path} 元素个数 {data.size} 与 shape {shape}（{expect}）不符")
    return data.reshape(shape)


def reference_atanh(x, dtype):
    """参考实现：float32 域内计算 atanh，再按输出 dtype 舍入。"""
    xf = x.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        ref = np.arctanh(xf)
    return ref.astype(dtype)


def cmd_gen(args):
    shape = parse_shape(args.shape)
    dtype = DTYPE_MAP[args.dtype]
    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    x = rng.uniform(args.low, args.high, size=shape).astype(dtype)

    x_path = os.path.join(args.outdir, "x.bin")
    x.tofile(x_path)
    print(f"[gen] shape={shape} dtype={args.dtype} range=[{args.low}, {args.high}]")
    print(f"[gen] 输入 x -> {x_path}")
    return 0


def cmd_check(args):
    shape = parse_shape(args.shape)
    dtype = DTYPE_MAP[args.dtype]

    x = load_bin(args.x, shape, dtype)
    y = load_bin(args.out, shape, dtype)
    ref = reference_atanh(x, dtype)

    out_f = y.astype(np.float32)
    ref_f = ref.astype(np.float32)

    print("=" * 64)
    print(" Atanh 结果校验（y = atanh(x)）")
    print("=" * 64)
    print(f"  shape        : {shape}")
    print(f"  dtype        : {args.dtype}")
    print(f"  元素总数     : {y.size}")
    print(f"  容差         : rtol={args.rtol}, atol={args.atol}")
    print(f"  输入范围     : [{float(np.min(x)):.4f}, {float(np.max(x)):.4f}]")

    # ---- 1. 非有限值（±inf / NaN）单独比对 -----------------------------------
    ref_finite = np.isfinite(ref_f)
    out_finite = np.isfinite(out_f)
    finite_mismatch = int(np.count_nonzero(ref_finite != out_finite))
    inf_pos = np.isinf(ref_f)
    inf_mismatch = int(np.count_nonzero(out_f[inf_pos] != ref_f[inf_pos]))
    special_bad = finite_mismatch + inf_mismatch
    print(f"  参考非有限元素数: {int(np.count_nonzero(~ref_finite))}（±inf / NaN）")

    # ---- 2. 有限值逐元素比对 -------------------------------------------------
    valid = ref_finite & out_finite
    if np.any(valid):
        abs_err = np.abs(out_f[valid] - ref_f[valid])
        rel_err = abs_err / np.maximum(np.abs(ref_f[valid]), args.atol)
        bad_mask = (abs_err > args.atol) & (rel_err > args.rtol)
        bad_cnt = int(np.count_nonzero(bad_mask))
        max_abs = float(np.max(abs_err))
        max_rel = float(np.max(rel_err))
        mean_abs = float(np.mean(abs_err))
    else:
        bad_cnt, max_abs, max_rel, mean_abs = 0, 0.0, 0.0, 0.0
        print("  [WARN] 没有可比较的有限元素，请检查输入数据")

    print(f"  最大绝对误差 : {max_abs:.6e}")
    print(f"  平均绝对误差 : {mean_abs:.6e}")
    print(f"  最大相对误差 : {max_rel:.6e}")
    print(f"  超差元素个数 : {bad_cnt}")
    print(f"  特殊值不符数 : {special_bad}")

    if bad_cnt > 0 or special_bad > 0:
        if bad_cnt > 0:
            flat_valid = np.flatnonzero(valid.reshape(-1))
            worst = int(flat_valid[int(np.argmax(np.where(bad_mask, abs_err, -1.0)))])
            idx = tuple(int(v) for v in np.unravel_index(worst, shape))
            print(f"  最大超差位置: {idx}")
            print(f"    x   = {float(x[idx])}")
            print(f"    y   = {float(y[idx])}")
            print(f"    ref = {float(ref[idx])}")
        if special_bad > 0:
            print("  特殊值（±inf / NaN）位置与参考不一致，请检查 |x|>=1 的边界处理")
        print(" 结论: FAIL")
        return 1

    print(" 结论: PASS（全部元素在容差范围内，特殊值语义一致）")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="Atanh 算子结果校验工具")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("gen", help="生成 float16 测试输入")
    gen.add_argument("--shape", nargs="+", type=int, default=[8, 16, 32, 64],
                     help="输入 shape（4 维），默认 8 16 32 64")
    gen.add_argument("--dtype", default="float16", choices=list(DTYPE_MAP.keys()))
    gen.add_argument("--outdir", default="./data")
    gen.add_argument("--low", type=float, default=-0.95, help="取值下界（需 > -1）")
    gen.add_argument("--high", type=float, default=0.95, help="取值上界（需 < 1）")
    gen.add_argument("--seed", type=int, default=2024)
    gen.set_defaults(func=cmd_gen)

    chk = sub.add_parser("check", help="比对算子输出与 numpy 参考结果")
    chk.add_argument("--x", required=True, help="输入 x 的 bin 文件")
    chk.add_argument("--out", required=True, help="算子输出 y 的 bin 文件")
    chk.add_argument("--shape", nargs="+", type=int, default=[8, 16, 32, 64])
    chk.add_argument("--dtype", default="float16", choices=list(DTYPE_MAP.keys()))
    chk.add_argument("--rtol", type=float, default=1e-2)
    chk.add_argument("--atol", type=float, default=1e-3)
    chk.set_defaults(func=cmd_check)

    return parser


def main():
    args = build_parser().parse_args()
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
