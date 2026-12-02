#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Relu 算子数据生成与验证脚本
用法:
  python3 gen_and_verify.py --mode gen     # 生成输入数据 input_x.bin
  python3 gen_and_verify.py --mode verify  # 对比算子输出 output_y.bin 与 numpy 参考
"""
import argparse
import os
import numpy as np

SHAPE = [4, 3, 2, 1]  # 4 维 [N4, N3, N2, N1]
DATA_DIR = os.path.dirname(os.path.abspath(__file__))


def gen_data():
    """生成 float16 输入数据，包含正负值以覆盖 Relu 全部分支"""
    rng = np.random.default_rng(42)
    x = rng.uniform(-1.0, 1.0, size=SHAPE).astype(np.float16)
    out_path = os.path.join(DATA_DIR, "input_x.bin")
    x.tofile(out_path)
    print(f"[gen] input saved to {out_path}, shape={SHAPE}, dtype=float16")


def verify_data():
    """读取算子输出并与 numpy 参考结果对比"""
    out_path = os.path.join(DATA_DIR, "output_y.bin")
    in_path = os.path.join(DATA_DIR, "input_x.bin")
    if not os.path.exists(out_path):
        print("[verify] output_y.bin not found, run the operator first.")
        return 1

    y = np.fromfile(out_path, dtype=np.float16).reshape(SHAPE)
    x = np.fromfile(in_path, dtype=np.float16).reshape(SHAPE)
    ref = np.maximum(0, x.astype(np.float32)).astype(np.float16)

    # Relu 为确定性 max 运算，float16 下结果应完全一致
    max_abs_err = np.abs(
        y.astype(np.float32) - ref.astype(np.float32)).max()
    print(f"[verify] max abs error = {max_abs_err}")
    passed = max_abs_err < 1e-4
    print(f"[verify] result: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["gen", "verify"], required=True)
    args = parser.parse_args()
    if args.mode == "gen":
        gen_data()
    else:
        raise SystemExit(verify_data())
