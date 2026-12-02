#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 InplaceRsqrt 算子输出。

用法:
    python3 verify_result.py [运行目录] [容差]

读取 <运行目录>/output/output_z.bin 与 <运行目录>/output/expected_z.bin，
逐元素比较相对误差（float16 精度按 1e-2 容差判断）。
"""
import os
import sys
import numpy as np

RTOL = 1e-2
ATOL = 1e-3


def main():
    run_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    out_path = os.path.join(run_dir, "output", "output_z.bin")
    exp_path = os.path.join(run_dir, "output", "expected_z.bin")

    if not (os.path.isfile(out_path) and os.path.isfile(exp_path)):
        print(f"[verify] missing file: {out_path} or {exp_path}")
        return 1

    out = np.fromfile(out_path, dtype=np.float16)
    exp = np.fromfile(exp_path, dtype=np.float16)
    if out.size != exp.size:
        print(f"[verify] size mismatch: got {out.size}, expected {exp.size}")
        return 1

    ok = np.isclose(out.astype(np.float32), exp.astype(np.float32), rtol=RTOL, atol=ATOL)
    if np.all(ok):
        print(f"[verify] PASS: {out.size} elements match (rtol={RTOL})")
        return 0

    bad = np.where(~ok)[0]
    print(f"[verify] FAIL: {bad.size}/{out.size} mismatch")
    for i in bad[:10]:
        print(f"  idx={i} got={out[i]} expected={exp[i]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
