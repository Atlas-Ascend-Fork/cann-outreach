#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_input_data.py —— atanh 算子测试输入数据生成脚本

生成 float16 类型的 4 维输入 [N4, N3, N2, N1]（ND 格式），保存为 .npy 文件，
供算子运行（直调/仿真/端到端）时使用。取值避开 |x| == 1（atanh 无定义）。

用法：
    python3 gen_input_data.py --shape 4 8 8 8 --output input_x.npy
"""
import argparse

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="generate atanh input data")
    parser.add_argument("--shape", type=int, nargs=4, default=[4, 8, 8, 8],
                        help="input shape [N4 N3 N2 N1], default: 4 8 8 8")
    parser.add_argument("--output", type=str, default="input_x.npy",
                        help="output .npy file path")
    parser.add_argument("--seed", type=int, default=2026, help="random seed")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    # 生成 (-0.99, 0.99) 内的数据，保证 atanh 定义域合法且可被 float16 表达
    data = rng.uniform(-0.99, 0.99, size=tuple(args.shape)).astype(np.float16)
    np.save(args.output, data)
    print(f"saved: {args.output}, shape={data.shape}, dtype={data.dtype}")


if __name__ == "__main__":
    main()
