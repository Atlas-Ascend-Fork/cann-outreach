#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 atanh 算子输出结果与 NumPy 参考值的一致性。"""
import sys
import numpy as np

def main(y_path="y.bin", y_ref_path="y_ref.bin", rtol=1e-2, atol=1e-2):
    y = np.fromfile(y_path, dtype=np.float16)
    y_ref = np.fromfile(y_ref_path, dtype=np.float16)
    if y.size != y_ref.size:
        print(f"[FAIL] 数据量不一致: y={y.size}, y_ref={y_ref.size}")
        return 1

    y32, ref32 = y.astype(np.float32), y_ref.astype(np.float32)
    max_abs_err = np.max(np.abs(y32 - ref32))
    ok = np.allclose(y32, ref32, rtol=rtol, atol=atol)

    if ok:
        print(f"[PASS] atanh 输出校验通过，最大绝对误差 = {max_abs_err:.6e}")
        return 0
    print(f"[FAIL] atanh 输出校验失败，最大绝对误差 = {max_abs_err:.6e}")
    return 1

if __name__ == "__main__":
    args = sys.argv[1:]
    sys.exit(main(*args))
