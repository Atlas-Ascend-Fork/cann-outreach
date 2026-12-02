#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
校验 atanh 算子输出：
- 读取 input/x.bin（算子输入）与 output/y.bin（算子输出）
- 以 numpy 的 atanh（float32 精度计算）作为参考
- float16 精度有限，采用相对/绝对误差混合容差判断

用法:
  python3 scripts/verify_result.py
"""
import os
import numpy as np

RTOL = 1e-2   # float16 有效精度约 3 位十进制数，相对误差阈值放宽到 1e-2
ATOL = 1e-3   # 绝对误差兜底，覆盖接近 0 的元素


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.normpath(os.path.join(base, "..", "input"))
    output_dir = os.path.normpath(os.path.join(base, "..", "output"))

    x_path = os.path.join(input_dir, "x.bin")
    y_path = os.path.join(output_dir, "y.bin")
    shape_path = os.path.join(input_dir, "shape.txt")

    for p in (x_path, y_path, shape_path):
        if not os.path.exists(p):
            raise FileNotFoundError("missing file: %s" % os.path.abspath(p))

    with open(shape_path) as f:
        shape = tuple(int(line.strip()) for line in f if line.strip())

    x = np.fromfile(x_path, dtype=np.float16)
    y = np.fromfile(y_path, dtype=np.float16)
    if x.size != np.prod(shape):
        raise ValueError("x size %d mismatches shape %r" % (x.size, shape))
    if y.size != x.size:
        raise ValueError("y size %d mismatches x size %d" % (y.size, x.size))

    # 参考值用 float32 计算，避免 numpy float16 迭代精度不足
    y_ref = np.arctanh(x.astype(np.float32)).astype(np.float16)

    # 混合容差: |y - y_ref| <= ATOL + RTOL * |y_ref|
    diff = np.abs(y.astype(np.float32) - y_ref.astype(np.float32))
    bound = ATOL + RTOL * np.abs(y_ref.astype(np.float32))
    bad = np.where(diff > bound)[0]

    if bad.size == 0:
        print("PASS: all %d elements match (rtol=%g, atol=%g)" % (y.size, RTOL, ATOL))
        return 0

    print("FAIL: %d / %d elements out of tolerance (rtol=%g, atol=%g)" % (bad.size, y.size, RTOL, ATOL))
    for i in bad[:10]:
        print("  idx=%d: got %.6f, expect %.6f" % (i, y[i], y_ref[i]))
    return 1


if __name__ == "__main__":
    sys_exit = main()
    raise SystemExit(sys_exit)
