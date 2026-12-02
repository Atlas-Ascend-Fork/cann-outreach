#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify.py —— Gcd123 算子结果校验脚本

将算子实际输出 out.bin 与期望输出 golden.bin 逐元素比较（float16 精确相等）。
用法:
    python3 verify.py --out ./data/out.bin --golden ./data/golden.bin
"""
import argparse
import os
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Gcd123 结果校验")
    parser.add_argument("--out", type=str, required=True, help="算子实际输出 out.bin 路径")
    parser.add_argument("--golden", type=str, required=True, help="期望输出 golden.bin 路径")
    args = parser.parse_args()

    for path in (args.out, args.golden):
        if not os.path.isfile(path):
            print("文件不存在: %s" % path)
            sys.exit(2)

    out = np.fromfile(args.out, dtype=np.float16)
    golden = np.fromfile(args.golden, dtype=np.float16)
    if out.size != golden.size:
        print("元素个数不一致: out=%d golden=%d" % (out.size, golden.size))
        sys.exit(1)

    if np.array_equal(out, golden):
        print("校验通过: %d 个元素全部一致" % golden.size)
        sys.exit(0)
    else:
        bad = np.nonzero(out != golden)[0]
        print("校验失败: %d/%d 个元素不一致，示例如下:" % (bad.size, golden.size))
        for i in bad[:10]:
            print("  index=%d out=%s golden=%s" % (i, out[i], golden[i]))
        sys.exit(1)


if __name__ == "__main__":
    main()
