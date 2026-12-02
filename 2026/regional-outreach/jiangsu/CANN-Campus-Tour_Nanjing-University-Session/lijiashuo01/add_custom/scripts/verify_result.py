#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py —— 对比 add_custom 算子输出 z.bin 与金标 golden.bin
用法: python verify_result.py [容差]
"""
import numpy as np
import sys

def verify(rtol=1e-3):
    z = np.fromfile("z.bin", dtype=np.float16)
    golden = np.fromfile("golden.bin", dtype=np.float16)
    if z.size != golden.size:
        print(f"[ERROR] 输出元素数不一致: z={z.size}, golden={golden.size}")
        return 1
    diff = np.abs(z.astype(np.float32) - golden.astype(np.float32))
    max_diff = diff.max()
    rel_err = diff / (np.abs(golden.astype(np.float32)) + 1e-6)
    if np.all(rel_err <= rtol) or max_diff == 0:
        print(f"[PASS] 验证通过, 最大绝对误差: {max_diff}")
        return 0
    else:
        print(f"[FAIL] 验证失败, 最大绝对误差: {max_diff}")
        return 1

if __name__ == "__main__":
    tol = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3
    sys.exit(verify(tol))
