#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gcd123 算子结果验证脚本
将算子实际输出 out.bin 与期望输出 golden.bin 逐元素比对。

用法:
    python3 verify_result.py [out_file] [golden_file]
默认路径为脚本目录下 data/out.bin 与 data/golden.bin。
"""

import os
import sys

import numpy as np


def main():
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    out_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(base, "out.bin")
    golden_file = sys.argv[2] if len(sys.argv) > 2 else os.path.join(base, "golden.bin")

    if not os.path.isfile(out_file):
        print("错误: 未找到算子输出文件 {}".format(out_file))
        return 1
    if not os.path.isfile(golden_file):
        print("错误: 未找到期望输出文件 {}".format(golden_file))
        return 1

    out = np.fromfile(out_file, dtype=np.float16)
    golden = np.fromfile(golden_file, dtype=np.float16)

    if out.size != golden.size:
        print("错误: 元素数不一致, out={} golden={}".format(out.size, golden.size))
        return 1

    if np.array_equal(out, golden):
        print("验证通过: {} 个元素全部一致".format(out.size))
        return 0

    diff = np.nonzero(out != golden)[0]
    print("验证失败: {} 个元素不一致".format(diff.size))
    for i in diff[:10]:
        print("  index {}: out={} golden={}".format(i, out[i], golden[i]))
    return 1


if __name__ == "__main__":
    sys.exit(main())
