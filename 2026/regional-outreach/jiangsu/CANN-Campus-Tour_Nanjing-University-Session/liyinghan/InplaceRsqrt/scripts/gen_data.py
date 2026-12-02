#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 InplaceRsqrt 的 float16 输入与 1/sqrt 参考结果（golden）。

输出默认写到系统临时目录，不会在工程目录里留数据文件。

    python3 scripts/gen_data.py --shape 2 3 8 16 --seed 0
"""
import argparse
import os
import tempfile

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", nargs=4, type=int, default=[2, 3, 8, 16],
                    metavar=("N4", "N3", "N2", "N1"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "inplace_rsqrt_data"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    shape = tuple(args.shape)

    x = rng.uniform(0.5, 4.0, size=shape).astype(np.float16)
    golden = (1.0 / np.sqrt(x.astype(np.float32))).astype(np.float16)

    x_path = os.path.join(args.out, "input_self.bin")
    g_path = os.path.join(args.out, "golden_out.bin")
    x.tofile(x_path)
    golden.tofile(g_path)

    print("shape      :", shape, "dtype: float16, 元素数:", x.size)
    print("input_self :", x_path)
    print("golden_out :", g_path)
    print("对齐检查   :", "32B 对齐" if x.size % 16 == 0 else "非 32B 对齐（尾块走 DataCopyPad）")
    print("说明       : 原位调用时输入/输出用同一块 device 内存，跑完拷回主机按 "
          "rtol=1e-3, atol=1e-3 与 golden_out.bin 比对。")


if __name__ == "__main__":
    main()
