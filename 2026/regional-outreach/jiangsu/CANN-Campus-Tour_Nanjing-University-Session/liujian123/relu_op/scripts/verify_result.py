#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证 Relu 算子输出结果。

以 input.bin 为基准计算 golden (max(x, 0))，与算子输出 output.bin 逐元素比较。

用法:
    python3 verify_result.py <input.bin> <output.bin>
"""
import sys
import numpy as np

EPS = 1e-3  # float16 精度容差


def main():
    if len(sys.argv) < 3:
        print("用法: python3 verify_result.py <input.bin> <output.bin>")
        return 1

    in_path, out_path = sys.argv[1], sys.argv[2]

    try:
        x = np.fromfile(in_path, dtype=np.float16)
    except IOError as e:
        print("读取输入失败: %s (%s)" % (in_path, e))
        return 1

    try:
        y = np.fromfile(out_path, dtype=np.float16)
    except IOError as e:
        print("读取算子输出失败: %s (%s)" % (out_path, e))
        return 1

    if x.size != y.size:
        print("错误: 元素数不一致, 输入 %d, 输出 %d" % (x.size, y.size))
        return 1

    golden = np.maximum(x, np.float16(0))

    diff = np.abs(golden.astype(np.float32) - y.astype(np.float32))
    bad = diff > EPS

    if bad.any():
        print("验证失败: %d/%d 个元素超出容差" % (bad.sum(), y.size))
        idx = np.where(bad)[0][:10]
        for i in idx:
            print("  idx=%d golden=%.6f actual=%.6f" % (i, golden[i], y[i]))
        return 1

    print("验证通过: 输出与 golden (max(x,0)) 一致, 共 %d 个元素" % y.size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
