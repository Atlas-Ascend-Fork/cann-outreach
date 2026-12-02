#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_result.py — 验证 add_custom 算子输出结果。

将算子实际输出 z_out.npy 与参考结果 z_ref.npy（由 gen_data.py 生成）逐元素比较，
相对误差阈值默认 1e-3（float16 精度范围内）。

用法：
    python3 verify_result.py --output z_out.npy --reference z_ref.npy
"""

import argparse

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="verify add_custom output")
    parser.add_argument("--output", type=str, required=True,
                        help="actual operator output (.npy)")
    parser.add_argument("--reference", type=str, required=True,
                        help="reference result (.npy)")
    parser.add_argument("--rtol", type=float, default=1e-3,
                        help="relative tolerance, default: 1e-3")
    args = parser.parse_args()

    z_out = np.load(args.output)
    z_ref = np.load(args.reference)

    if z_out.shape != z_ref.shape:
        print(f"[FAIL] shape mismatch: output {z_out.shape} vs reference {z_ref.shape}")
        raise SystemExit(1)

    if np.allclose(z_out.astype(np.float32), z_ref.astype(np.float32),
                   rtol=args.rtol, atol=1e-3):
        max_err = np.max(np.abs(z_out.astype(np.float32) - z_ref.astype(np.float32)))
        print(f"[PASS] result verified, max abs error = {max_err:.6f}")
    else:
        bad = np.sum(~np.isclose(z_out.astype(np.float32), z_ref.astype(np.float32),
                                 rtol=args.rtol, atol=1e-3))
        print(f"[FAIL] {bad} element(s) exceed tolerance")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
