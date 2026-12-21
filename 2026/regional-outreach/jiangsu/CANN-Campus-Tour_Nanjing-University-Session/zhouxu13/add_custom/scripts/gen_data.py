#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子测试数据生成脚本（CPU 参考实现）

生成内容：
  - x、y 的 fp16 测试输入（.bin，ND 连续排布，2 维 [N2, N1]）
  - z_ref = x + y 的 CPU 参考输出（.bin）
  - golden.json 记录 Shape、dtype 与统计信息，供比对脚本使用

用法：
  python3 scripts/gen_data.py [--shape N2 N1] [--seed 42] [--outdir output]
"""
import argparse
import json
import os

import numpy as np


def gen(shape, seed, outdir):
    rng = np.random.default_rng(seed)
    n2, n1 = shape
    x = rng.standard_normal((n2, n1)).astype(np.float16)
    y = rng.standard_normal((n2, n1)).astype(np.float16)
    z_ref = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    os.makedirs(outdir, exist_ok=True)
    x.tofile(os.path.join(outdir, "x.bin"))
    y.tofile(os.path.join(outdir, "y.bin"))
    z_ref.tofile(os.path.join(outdir, "z_ref.bin"))

    meta = {
        "op": "add_custom",
        "shape": [int(n2), int(n1)],
        "dtype": "float16",
        "format": "ND",
        "seed": seed,
        "x_stats": {"min": float(x.min()), "max": float(x.max())},
        "y_stats": {"min": float(y.min()), "max": float(y.max())},
    }
    with open(os.path.join(outdir, "golden.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("generated x.bin / y.bin / z_ref.bin / golden.json in %s, shape=[%d, %d]" % (outdir, n2, n1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="add_custom test data generator")
    parser.add_argument("--shape", nargs=2, type=int, default=[1024, 512], metavar=("N2", "N1"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", default="output")
    args = parser.parse_args()
    gen(args.shape, args.seed, args.outdir)
