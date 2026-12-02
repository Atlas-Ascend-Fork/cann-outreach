#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 算子结果校验脚本。

将算子实际输出 z.bin 与 gen_data.py 生成的 z_ref.bin 比对：
    - 断言元素个数一致；
    - 统计最大绝对误差 / 最大相对误差；
    - 全部满足容差则返回 0，否则返回 1。

用法：
    python3 verify_result.py --z ./data/z.bin --ref ./data/z_ref.bin --tol 1e-3
"""

import argparse
import sys

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="校验 add_custom 输出")
    parser.add_argument("--z", type=str, required=True, help="算子实际输出文件（fp16）")
    parser.add_argument("--ref", type=str, required=True, help="参考输出文件（fp16）")
    parser.add_argument("--tol", type=float, default=1e-3, help="允许的最大绝对误差")
    args = parser.parse_args()

    z = np.fromfile(args.z, dtype=np.float16)
    ref = np.fromfile(args.ref, dtype=np.float16)

    if z.size != ref.size:
        print(f"[verify] 元素个数不一致：z={z.size} ref={ref.size}")
        return 1

    z32 = z.astype(np.float32)
    ref32 = ref.astype(np.float32)
    abs_err = np.abs(z32 - ref32)
    denom = np.maximum(np.abs(ref32), np.finfo(np.float32).tiny)
    rel_err = abs_err / denom

    max_abs = float(abs_err.max()) if abs_err.size else 0.0
    max_rel = float(rel_err.max()) if rel_err.size else 0.0
    bad = int(np.count_nonzero(abs_err > args.tol))

    print(f"[verify] 元素个数   : {z.size}")
    print(f"[verify] 最大绝对误差: {max_abs:.6e}")
    print(f"[verify] 最大相对误差: {max_rel:.6e}")
    print(f"[verify] 超差元素数  : {bad}（容差 {args.tol:.1e}）")

    if bad == 0:
        print("[verify] PASS")
        return 0

    print("[verify] FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
