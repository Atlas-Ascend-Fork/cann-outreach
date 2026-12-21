#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 add_custom 的 golden 数据（x.dat / y.dat / z_golden.dat）。

数据为 little-endian float16 二进制，供 msame / 单算子仿真工具在昇腾环境
上做逐元素对比。z_golden 以 float32 精度累加后回投 float16，与
AscendC::Add 的浮点行为一致。

用法：
  python3 gen_golden.py                       # 缺省 [64, 256]
  python3 gen_golden.py --size 128 128 --outdir ./golden
"""
import argparse
import os
import sys

import numpy as np

UNIT_SIZE = 8 * 8 * 2 * 128  # 与 Host 侧 Tiling 分块模型一致


def main():
    parser = argparse.ArgumentParser(description="add_custom golden data generator")
    parser.add_argument("--size", type=int, nargs=2, default=[64, 256],
                        metavar=("N2", "N1"), help="input shape, e.g. 64 256")
    parser.add_argument("--outdir", type=str, default="./golden", help="output dir")
    parser.add_argument("--seed", type=int, default=1234, help="random seed")
    args = parser.parse_args()

    m, n = args.size
    total = m * n
    if total == 0 or total % UNIT_SIZE != 0:
        sys.exit(f"[FAIL] total elements ({total}) must be a non-zero multiple "
                 f"of {UNIT_SIZE} (tiling constraint).")

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    x = rng.standard_normal((m, n)).astype(np.float16)
    y = rng.standard_normal((m, n)).astype(np.float16)
    z = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    for name, arr in (("x.dat", x), ("y.dat", y), ("z_golden.dat", z)):
        path = os.path.join(args.outdir, name)
        arr.astype(np.dtype("<f2")).tofile(path)
        print(f"[OK] {path}  shape=({m},{n})  dtype=float16  bytes={arr.nbytes}")

    print("[INFO] Run add_custom on device with x.dat/y.dat as inputs, then "
          "compare output z against z_golden.dat element-wise.")


if __name__ == "__main__":
    main()
