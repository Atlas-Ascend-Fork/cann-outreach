#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Relu 算子输出校验脚本

将算子实际输出 y.bin 与期望输出 golden.bin 逐元素比较，
统计最大绝对误差（MARE 辅助指标）并判定用例是否通过。

用法：
    python3 test_relu.py --output ./data/y.bin --golden ./data/golden.bin
"""

import argparse
import os
import sys

import numpy as np

# 允许的最大绝对误差（float16 精度下 relu 为精确比较，留少量冗余）
MAX_ABS_ERR = 1e-6


def parse_args():
    parser = argparse.ArgumentParser(description="Relu 算子输出校验")
    parser.add_argument("--output", type=str, required=True,
                        help="算子实际输出数据文件 y.bin")
    parser.add_argument("--golden", type=str, required=True,
                        help="期望输出数据文件 golden.bin（由 gen_data.py 生成）")
    return parser.parse_args()


def main():
    args = parse_args()
    for path in (args.output, args.golden):
        if not os.path.isfile(path):
            print("错误: 文件不存在: {}".format(path))
            sys.exit(1)

    y = np.fromfile(args.output, dtype=np.float16)
    golden = np.fromfile(args.golden, dtype=np.float16)

    if y.size != golden.size:
        print("错误: 数据量不一致 output={} golden={}".format(y.size, golden.size))
        sys.exit(1)

    diff = np.abs(y.astype(np.float32) - golden.astype(np.float32))
    max_abs_err = float(diff.max()) if diff.size else 0.0
    mismatch = int(np.count_nonzero(diff > MAX_ABS_ERR))

    print("元素总数   : {}".format(y.size))
    print("最大绝对误差: {:.8f}".format(max_abs_err))
    print("不匹配元素数: {}".format(mismatch))

    if mismatch == 0:
        print("[PASS] Relu 算子输出与期望结果一致")
        sys.exit(0)
    print("[FAIL] Relu 算子输出与期望结果不一致")
    sys.exit(1)


if __name__ == "__main__":
    main()
