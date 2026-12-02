#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子的输入数据与基准结果（float16 二进制，ND，2 维 [N2, N1]）。

输出文件（默认写入 <out-dir>/）:
    x.bin        输入 x，float16，按行优先（ND）连续存放
    y.bin        输入 y，float16
    z_golden.bin 基准结果 z = x + y，float16

示例:
    python3 scripts/gen_data.py --n2 32 --n1 1024
    python3 scripts/gen_data.py --n2 7 --n1 13 --out-dir /tmp/add_custom_data
"""

import argparse
import os
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="生成 add_custom 算子测试数据")
    parser.add_argument("--n2", type=int, default=32, help="第 0 维长度（行数）")
    parser.add_argument("--n1", type=int, default=1024, help="第 1 维长度（列数）")
    parser.add_argument("--seed", type=int, default=2024, help="随机种子")
    parser.add_argument("--value-range", type=float, default=8.0,
                        help="随机数取值范围 [-value_range, value_range]")
    parser.add_argument("--out-dir", default=None,
                        help="输出目录，默认 <当前目录>/artifacts")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.n2 <= 0 or args.n1 <= 0:
        sys.exit("ERROR: --n2 与 --n1 必须为正整数")

    try:
        import numpy as np
    except ImportError:
        sys.exit("ERROR: 需要 numpy，请先执行 pip3 install numpy")

    out_dir = args.out_dir or os.path.join(os.getcwd(), "artifacts")
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    low, high = -abs(args.value_range), abs(args.value_range)
    x = rng.uniform(low, high, size=(args.n2, args.n1)).astype(np.float16)
    y = rng.uniform(low, high, size=(args.n2, args.n1)).astype(np.float16)
    # 以 float32 做一次加法后再舍入到 float16，降低双舍入带来的偏差
    z_golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    x_path = os.path.join(out_dir, "x.bin")
    y_path = os.path.join(out_dir, "y.bin")
    z_path = os.path.join(out_dir, "z_golden.bin")
    x.tofile(x_path)
    y.tofile(y_path)
    z_golden.tofile(z_path)

    print("[gen_data] shape = [{}, {}], dtype = float16, format = ND".format(args.n2, args.n1))
    print("[gen_data] 元素个数 = {}".format(args.n2 * args.n1))
    for path in (x_path, y_path, z_path):
        print("[gen_data] 写入 {} ({} 字节)".format(path, os.path.getsize(path)))


if __name__ == "__main__":
    main()
