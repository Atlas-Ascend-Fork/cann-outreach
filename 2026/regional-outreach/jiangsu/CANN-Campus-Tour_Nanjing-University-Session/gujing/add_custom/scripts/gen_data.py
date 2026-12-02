#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 测试数据生成脚本。

生成 add_custom 算子所需的三份二进制数据（float16，ND 连续排布，行优先）：

    input_x.bin   输入 x，Shape [N2, N1]
    input_y.bin   输入 y，Shape [N2, N1]
    golden_z.bin  CPU 参考结果 z = x + y（float32 计算后按 float16 舍入）

用法：
    python3 scripts/gen_data.py --n2 32 --n1 1024 --out ./output
    python3 scripts/gen_data.py --shape 32,1024 --seed 1234 --out ./output

说明：
    - 元素总数会按 16 元素（32B）向上对齐，尾部补 0，与 Host 驱动的对齐策略保持一致；
    - golden 采用 float32 累加后一次性舍入到 float16，避免 half 中途舍入引入偏差；
    - 优先使用 numpy；未安装 numpy 时自动退化为标准库实现（结果略有差异，但同为合法 float16）。
"""

import argparse
import os
import random
import struct
import sys

ALIGN_ELEM_NUM = 16
VALUE_RANGE = 4.0      # 输入取值范围 [-4, 4)，落在 float16 的高精度区间
QUANT_STEP = 0.25      # 纯 Python 回退路径的量化步长


def align_up(value: int, align: int) -> int:
    return (value + align - 1) // align * align


def parse_shape(text: str):
    parts = [p.strip() for p in text.replace("x", ",").split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError("shape 需要是 2 维，例如 32,1024")
    return int(parts[0]), int(parts[1])


def write_half(path: str, values) -> int:
    """把序列按 float16 写入文件，返回字节数。"""
    data = struct.pack("<{}e".format(len(values)), *values)
    with open(path, "wb") as fp:
        fp.write(data)
    return len(data)


def gen_with_numpy(n2: int, n1: int, seed: int, out_dir: str):
    import numpy as np

    total = n2 * n1
    aligned = align_up(total, ALIGN_ELEM_NUM)
    rng = np.random.default_rng(seed)

    x = rng.uniform(-VALUE_RANGE, VALUE_RANGE, size=aligned).astype(np.float16)
    y = rng.uniform(-VALUE_RANGE, VALUE_RANGE, size=aligned).astype(np.float16)
    x[total:] = np.float16(0.0)   # 对齐 padding 补 0
    y[total:] = np.float16(0.0)

    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    x.tofile(os.path.join(out_dir, "input_x.bin"))
    y.tofile(os.path.join(out_dir, "input_y.bin"))
    golden.tofile(os.path.join(out_dir, "golden_z.bin"))
    return total, aligned, "numpy"


def gen_with_stdlib(n2: int, n1: int, seed: int, out_dir: str):
    total = n2 * n1
    aligned = align_up(total, ALIGN_ELEM_NUM)
    rng = random.Random(seed)

    steps = int(VALUE_RANGE * 2 / QUANT_STEP)
    x = [rng.randrange(-steps // 2, steps // 2) * QUANT_STEP for _ in range(total)]
    y = [rng.randrange(-steps // 2, steps // 2) * QUANT_STEP for _ in range(total)]
    x += [0.0] * (aligned - total)
    y += [0.0] * (aligned - total)

    # 输入本身即可被 float16 精确表示，故 float32 累加后无需再舍入
    golden = [a + b for a, b in zip(x, y)]

    write_half(os.path.join(out_dir, "input_x.bin"), x)
    write_half(os.path.join(out_dir, "input_y.bin"), y)
    write_half(os.path.join(out_dir, "golden_z.bin"), golden)
    return total, aligned, "stdlib"


def main() -> int:
    parser = argparse.ArgumentParser(description="generate add_custom test data")
    parser.add_argument("--n2", type=int, default=None, help="第 0 维长度，默认 32")
    parser.add_argument("--n1", type=int, default=None, help="第 1 维长度，默认 1024")
    parser.add_argument("--shape", type=str, default=None, help="形如 32,1024，优先于 --n2/--n1")
    parser.add_argument("--seed", type=int, default=0, help="随机种子，默认 0")
    parser.add_argument("--out", type=str, default="./output", help="输出目录，默认 ./output")
    args = parser.parse_args()

    try:
        if args.shape:
            n2, n1 = parse_shape(args.shape)
        else:
            n2 = args.n2 if args.n2 is not None else 32
            n1 = args.n1 if args.n1 is not None else 1024
    except ValueError as exc:
        print("[ERROR] {}".format(exc), file=sys.stderr)
        return 1
    if n2 <= 0 or n1 <= 0:
        print("[ERROR] n2 / n1 必须为正整数", file=sys.stderr)
        return 1

    os.makedirs(args.out, exist_ok=True)

    try:
        total, aligned, backend = gen_with_numpy(n2, n1, args.seed, args.out)
    except ImportError:
        print("[WARN] 未安装 numpy，退化为标准库生成（步长 {}）".format(QUANT_STEP))
        total, aligned, backend = gen_with_stdlib(n2, n1, args.seed, args.out)

    print("[INFO] shape = [{}, {}], total = {} (aligned {})".format(n2, n1, total, aligned))
    print("[INFO] seed = {}, backend = {}".format(args.seed, backend))
    print("[INFO] written to {}".format(os.path.abspath(args.out)))
    for name in ("input_x.bin", "input_y.bin", "golden_z.bin"):
        path = os.path.join(args.out, name)
        print("       {:14s} {:8d} bytes".format(name, os.path.getsize(path)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
