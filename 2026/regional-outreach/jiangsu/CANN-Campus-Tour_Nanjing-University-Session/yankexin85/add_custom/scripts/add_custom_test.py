#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子数据准备与结果校验脚本（CPU 侧参考实现）
生成 float16 的 x、y 随机张量，计算期望结果 z = x + y 并保存为 .bin 文件，
供 Ascend 环境下运行算子后做逐元素比对。

用法:
    python3 scripts/add_custom_test.py [N2] [N1] [输出目录]
默认 N2=8, N1=2048, 输出到 scripts/output/
"""
import os
import sys

import numpy as np


def main():
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    out_dir = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(42)
    x = rng.standard_normal((n2, n1)).astype(np.float16)
    y = rng.standard_normal((n2, n1)).astype(np.float16)
    z = (x + y).astype(np.float16)

    np.save(os.path.join(out_dir, "x_golden.npy"), x)
    np.save(os.path.join(out_dir, "y_golden.npy"), y)
    np.save(os.path.join(out_dir, "z_golden.npy"), z)
    x.tofile(os.path.join(out_dir, "x.bin"))
    y.tofile(os.path.join(out_dir, "y.bin"))
    z.tofile(os.path.join(out_dir, "z_golden.bin"))

    print(f"[OK] shape=({n2},{n1}) dtype=float16")
    print(f"     数据已生成到: {out_dir}")
    print(f"     运行算子后用 z_golden.bin 逐元素比对（容差建议 1e-3）")


if __name__ == "__main__":
    main()
