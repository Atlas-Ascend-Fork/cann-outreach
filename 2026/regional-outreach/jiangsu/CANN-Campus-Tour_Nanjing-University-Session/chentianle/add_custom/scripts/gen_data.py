#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子输入数据与标杆结果生成脚本

生成 float16 的输入 x、y（二进制文件）以及标杆结果 golden z = x + y，
供算子验证脚本 scripts/verify_result.py 使用。

用法示例（shape 为 [N2, N1]，默认 [8, 2048]）：
    python3 gen_data.py --shape 8 2048 --output ./data
"""

import argparse
import json
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="gen input data and golden result for add_custom")
    parser.add_argument("--shape", type=int, nargs=2, default=[8, 2048],
                        metavar=("N2", "N1"), help="张量 shape，二维，如 8 2048")
    parser.add_argument("--output", type=str, default="./data",
                        help="数据文件输出目录，默认 ./data")
    args = parser.parse_args()

    n2, n1 = args.shape
    total = n2 * n1
    if total % 2048 != 0:
        print("[WARN] 当前 tiling 要求元素总数（N2*N1）能被 2048 整除，否则算子结果可能不正确")

    os.makedirs(args.output, exist_ok=True)

    x = np.random.uniform(-10.0, 10.0, size=total).astype(np.float16)
    y = np.random.uniform(-10.0, 10.0, size=total).astype(np.float16)
    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    x.astype(np.float16).tofile(os.path.join(args.output, "input_x.bin"))
    y.astype(np.float16).tofile(os.path.join(args.output, "input_y.bin"))
    golden.tofile(os.path.join(args.output, "golden.bin"))

    meta = {"shape": [n2, n1], "dtype": "float16", "format": "ND", "op": "add_custom"}
    with open(os.path.join(args.output, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("[INFO] shape = [%d, %d], 元素数 = %d" % (n2, n1, total))
    print("[INFO] 已生成 input_x.bin / input_y.bin / golden.bin / meta.json 到 %s" % args.output)


if __name__ == "__main__":
    main()
