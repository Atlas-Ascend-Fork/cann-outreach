#!/usr/bin/env python3
"""AddCustom 算子结果验证脚本：比对算子输出与 golden。

用法（在算子工程根目录 add_custom/ 下执行）:
    python3 scripts/verify_result.py [output_dir] [golden_dir]

默认:
    output_dir = ./output   （execute_add_op 落盘的 output/{case1..case4}.bin）
    golden_dir = ./input    （gen_data.py 生成的 input/{case1..case4}_golden.bin）
"""
import os
import sys

import numpy as np

CASES = ["case1", "case2", "case3", "case4"]


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "output"
    golden_dir = sys.argv[2] if len(sys.argv) > 2 else "input"

    all_pass = True
    for name in CASES:
        out_path = os.path.join(out_dir, f"{name}.bin")
        golden_path = os.path.join(golden_dir, f"{name}_golden.bin")
        if not (os.path.exists(out_path) and os.path.exists(golden_path)):
            print(f"[SKIP] {name}: missing {out_path} or {golden_path}")
            all_pass = False
            continue
        out = np.fromfile(out_path, dtype=np.float16)
        golden = np.fromfile(golden_path, dtype=np.float16)
        if out.shape != golden.shape:
            print(f"[FAIL] {name}: size mismatch {out.size} vs {golden.size}")
            all_pass = False
            continue
        mismatch = np.count_nonzero(out != golden)
        if mismatch == 0:
            print(f"[PASS] {name}: {out.size} elements all match")
        else:
            idx = np.flatnonzero(out != golden)[0]
            print(f"[FAIL] {name}: {mismatch} mismatches, first at [{idx}]: "
                  f"out={out[idx]:.6f}, golden={golden[idx]:.6f}")
            all_pass = False

    print("test pass" if all_pass else "test failed")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
