#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子的输入数据与参考结果（golden）。

在 scripts/ 目录下生成：
  input_x.bin  -- 输入张量 x，float16，shape [16, 128]
  input_y.bin  -- 输入张量 y，float16，shape [16, 128]
  golden.bin   -- 参考结果 z = x + y，float16，shape [16, 128]
"""
import os

import numpy as np

# 与算子约定的测试 shape：二维 [N2, N1]，float16，ND
SHAPE = (16, 128)
DT = np.float16


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    rng = np.random.default_rng(42)

    x = rng.standard_normal(SHAPE).astype(DT)
    y = rng.standard_normal(SHAPE).astype(DT)
    golden = (x + y).astype(DT)

    for name, arr in [("input_x.bin", x), ("input_y.bin", y), ("golden.bin", golden)]:
        path = os.path.join(out_dir, name)
        arr.tofile(path)
        print(f"已生成 {path}: shape={arr.shape}, dtype={arr.dtype}")


if __name__ == "__main__":
    main()
