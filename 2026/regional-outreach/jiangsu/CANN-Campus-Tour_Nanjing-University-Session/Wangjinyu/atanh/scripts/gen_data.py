#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 atanh 算子测试输入数据：
- dtype: float16
- shape: 4 维 [N4, N3, N2, N1]，默认 [4, 4, 4, 4]
- 保证总元素数满足 tiling 整除约束（为 BLOCK_DIM * TILE_NUM = 64 的倍数）
- 取值范围 (-0.9, 0.9)，避免 |x| 过接近 1 导致 atanh 溢出、便于 float16 误差对比

输出:
  input/x.bin      输入数据（float16 二进制）
  input/shape.txt  shape 信息，每行一个维度
"""
import os
import sys
import numpy as np

# tiling 约束: totalLength % (BLOCK_DIM * TILE_NUM) == 0
BLOCK_DIM = 8
TILE_NUM = 8
ALIGN = BLOCK_DIM * TILE_NUM  # 64


def check_shape(shape):
    if len(shape) != 4:
        raise ValueError("shape must be 4 dims [N4, N3, N2, N1], got %r" % (shape,))
    total = int(np.prod(shape))
    if total % ALIGN != 0:
        raise ValueError(
            "total elements (%d) must be divisible by blockDim*tileNum = %d" % (total, ALIGN))
    return total


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "input")
    os.makedirs(out_dir, exist_ok=True)

    # 默认 shape [4,4,4,4]，总元素数 64，恰好满足 64 整除约束
    shape = [4, 4, 4, 4]
    if len(sys.argv) > 1:
        shape = [int(d) for d in sys.argv[1:5]]
    total = check_shape(shape)

    rng = np.random.default_rng(42)
    # float16 可精确表示，atanh 在 |x|<0.9 时梯度有限，float16 误差可控
    x = (rng.uniform(-0.9, 0.9, size=total)).astype(np.float16)

    x.tofile(os.path.join(out_dir, "x.bin"))
    with open(os.path.join(out_dir, "shape.txt"), "w") as f:
        f.write("\n".join(str(d) for d in shape) + "\n")

    print("shape: %s, total: %d" % (shape, total))
    print("input data saved to %s/x.bin" % os.path.abspath(out_dir))


if __name__ == "__main__":
    main()
