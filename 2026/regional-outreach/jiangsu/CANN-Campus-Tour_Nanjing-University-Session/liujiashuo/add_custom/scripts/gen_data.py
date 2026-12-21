#!/usr/bin/env python3
"""add_custom 测试数据生成与精度验证脚本。

用法：
    python3 gen_data.py [--shape N2 N1] [--outdir DIR] [--seed SEED]

行为：
    1. 生成随机 float16 输入 x、y（默认 shape [8, 256]，范围 [-10, 10]）
    2. 以 float16 精度计算参考结果 z_ref = x + y（numpy 原生 float16 加法）
    3. 将 x.dat / y.dat / z_ref.dat 写入输出目录（ND 连续布局，raw float16）
    4. 若目录下存在实测结果 z.dat（如 C++ 精度比对程序产出），
       则自动执行逐元素比对并输出最大绝对误差与通过率

说明：
    本脚本仅依赖 numpy。若无 GPU/NPU 环境，可直接在 x86 主机上运行，
    用于生成测试数据或离线校验 C++ 比对程序的输出。
"""

import argparse
import os
import sys

import numpy as np


def generate(shape, seed):
    """生成随机 float16 输入与参考输出。"""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-10.0, 10.0, size=shape).astype(np.float16)
    y = rng.uniform(-10.0, 10.0, size=shape).astype(np.float16)
    z_ref = x + y  # numpy 按 float16 精度执行加法，与算子语义一致
    return x, y, z_ref


def save(dat_path, arr):
    arr.astype(np.float16).tofile(dat_path)


def load(dat_path, shape):
    return np.fromfile(dat_path, dtype=np.float16).reshape(shape)


def compare(outdir, shape, atol=1e-2, rtol=1e-2):
    """若存在 z.dat 则执行比对，返回是否通过。"""
    z_path = os.path.join(outdir, "z.dat")
    if not os.path.exists(z_path):
        print("[compare] z.dat not found, skip precision comparison.")
        print("[compare] Run the C++ precision-check program or an MSXIT "
              "inference job first, then re-run this script.")
        return None

    z = load(z_path, shape)
    x = load(os.path.join(outdir, "x.dat"), shape)
    y = load(os.path.join(outdir, "y.dat"), shape)
    z_ref = x + y

    diff = np.abs(z.astype(np.float32) - z_ref.astype(np.float32))
    tol = atol + rtol * np.abs(z_ref.astype(np.float32))
    passed = bool(np.all(diff <= tol))
    print(f"[compare] max abs diff = {diff.max():.6e}, "
          f"pass rate = {np.count_nonzero(diff <= tol) / diff.size:.4%}")
    print(f"[compare] {'PASS' if passed else 'FAIL'} "
          f"(atol={atol}, rtol={rtol})")
    return passed


def main():
    parser = argparse.ArgumentParser(description="add_custom test data generator")
    parser.add_argument("--shape", nargs=2, type=int, default=[8, 256],
                        metavar=("N2", "N1"), help="input shape, default 8 256")
    parser.add_argument("--outdir", default="test_data", help="output directory")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    args = parser.parse_args()

    n2, n1 = args.shape
    if n2 <= 0 or n1 <= 0:
        print("ERROR: shape dims must be positive", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.outdir, exist_ok=True)
    x, y, z_ref = generate((n2, n1), args.seed)
    save(os.path.join(args.outdir, "x.dat"), x)
    save(os.path.join(args.outdir, "y.dat"), y)
    save(os.path.join(args.outdir, "z_ref.dat"), z_ref)
    print(f"[gen] wrote x.dat / y.dat / z_ref.dat, shape=[{n2}, {n1}], "
          f"outdir={args.outdir}")

    compare(args.outdir, (n2, n1))


if __name__ == "__main__":
    main()