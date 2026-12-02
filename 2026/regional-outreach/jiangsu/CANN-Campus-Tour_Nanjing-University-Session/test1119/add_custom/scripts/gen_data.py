#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 算子测试数据生成脚本。

为 z = x + y（shape [N2, N1]，float16，ND）生成输入与参考输出，
供 CPU 调试版 / NPU 运行版读取比对。

用法：
    python3 gen_data.py --n2 32 --n1 1024 --out ./data
产物（默认 FP16 原始二进制，按行优先排列）：
    x.bin      输入 x
    y.bin      输入 y
    z_ref.bin  参考输出 z = x + y（float16 舍入）
"""

import argparse
import os

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 add_custom 测试数据")
    parser.add_argument("--n2", type=int, default=32, help="第 0 维长度")
    parser.add_argument("--n1", type=int, default=1024, help="第 1 维长度")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子")
    parser.add_argument("--out", type=str, default="./data", help="输出目录")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 取值控制在 [-8, 8)，避免 fp16 相加溢出
    x = rng.uniform(-8.0, 8.0, size=(args.n2, args.n1)).astype(np.float16)
    y = rng.uniform(-8.0, 8.0, size=(args.n2, args.n1)).astype(np.float16)
    z_ref = (x + y).astype(np.float16)

    for name, arr in (("x.bin", x), ("y.bin", y), ("z_ref.bin", z_ref)):
        path = os.path.join(args.out, name)
        arr.tofile(path)
        print(f"[gen_data] {path}  shape={arr.shape}  dtype={arr.dtype}")

    # 顺带导出一份可读文本，便于人工核对前若干元素
    txt = os.path.join(args.out, "preview.txt")
    with open(txt, "w", encoding="utf-8") as fp:
        for i in range(min(args.n2, 4)):
            for j in range(min(args.n1, 8)):
                fp.write(f"[{i},{j}] x={x[i, j]} y={y[i, j]} z={z_ref[i, j]}\n")
    print(f"[gen_data] {txt}")


if __name__ == "__main__":
    main()
