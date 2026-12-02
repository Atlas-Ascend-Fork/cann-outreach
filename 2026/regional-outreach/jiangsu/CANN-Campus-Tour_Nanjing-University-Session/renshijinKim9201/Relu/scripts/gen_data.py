#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py —— 生成 Relu 算子的测试数据

生成内容（默认输出到 build_out/testdata/）：
    input_x.bin  : 4 维 ND、float16、连续存储的输入数据
    golden_y.bin : numpy 计算的黄金结果（y = max(x, 0)）
    input_x.npy / golden_y.npy : 同样的数据，便于人工检查

用法：
    python3 gen_data.py --shape 2,3,5,7
    python3 gen_data.py --shape 2,3,5,7 --outdir /tmp/relu_data
"""

import argparse
import os
import sys

import numpy as np


def parse_shape(text):
    parts = [p for p in text.replace("x", ",").replace("*", ",").split(",") if p.strip()]
    dims = [int(p) for p in parts]
    if len(dims) != 4:
        raise ValueError("shape 必须是 4 维，例如 2,3,5,7")
    if any(d <= 0 for d in dims):
        raise ValueError("每个维度都必须大于 0")
    return dims


def main():
    parser = argparse.ArgumentParser(description="生成 Relu 测试数据")
    parser.add_argument("--shape", default="2,3,5,7", help="4 维 shape，默认 2,3,5,7")
    parser.add_argument("--outdir", default="build_out/testdata", help="输出目录")
    parser.add_argument("--seed", type=int, default=2024, help="随机种子")
    args = parser.parse_args()

    shape = parse_shape(args.shape)
    os.makedirs(args.outdir, exist_ok=True)

    rng = np.random.RandomState(args.seed)
    x = rng.uniform(-8.0, 8.0, size=shape).astype(np.float16)

    # 插入少量边界值：fp16 极值、±0、正负小数
    edges = np.array([-65504.0, -1.0, -0.0, 0.0, 1.0, 65504.0, -6e-08, 6e-08], dtype=np.float16)
    flat = x.reshape(-1)
    cnt = min(edges.size, flat.size)
    flat[:cnt] = edges[:cnt]
    x = flat.reshape(shape)

    y = np.maximum(x, np.float16(0.0))

    x_path = os.path.join(args.outdir, "input_x.bin")
    y_path = os.path.join(args.outdir, "golden_y.bin")
    x.tofile(x_path)
    y.tofile(y_path)
    np.save(os.path.join(args.outdir, "input_x.npy"), x)
    np.save(os.path.join(args.outdir, "golden_y.npy"), y)

    print("[gen_data] shape      : %s" % str(shape))
    print("[gen_data] total      : %d" % x.size)
    print("[gen_data] dtype      : float16")
    print("[gen_data] input      : %s (%d B)" % (x_path, os.path.getsize(x_path)))
    print("[gen_data] golden     : %s (%d B)" % (y_path, os.path.getsize(y_path)))
    print("[gen_data] x range    : [%.4f, %.4f]" % (float(x.min()), float(x.max())))
    print("[gen_data] y range    : [%.4f, %.4f]" % (float(y.min()), float(y.max())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
