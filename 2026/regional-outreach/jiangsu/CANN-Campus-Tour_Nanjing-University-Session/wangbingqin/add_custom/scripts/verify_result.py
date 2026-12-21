#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""比对 add_custom 算子输出二进制与 Golden 参考输出。

用法示例:
    python3 scripts/verify_result.py --output ./test_data/output_z.bin --golden ./test_data/golden.bin
"""

import argparse
import sys
import numpy as np


def verify_result(output_path: str, golden_path: str, rtol: float = 1e-3, atol: float = 1e-3) -> bool:
    output = np.fromfile(output_path, dtype=np.float16)
    golden = np.fromfile(golden_path, dtype=np.float16)

    if output.shape != golden.shape:
        print(f"[FAIL] Element count mismatch: output={output.size}, golden={golden.size}")
        return False

    out_f32 = output.astype(np.float32)
    gold_f32 = golden.astype(np.float32)

    abs_diff = np.abs(out_f32 - gold_f32)
    rel_diff = abs_diff / np.maximum(np.abs(gold_f32), 1e-6)
    max_abs = float(np.max(abs_diff)) if abs_diff.size > 0 else 0.0
    max_rel = float(np.max(rel_diff)) if rel_diff.size > 0 else 0.0

    passed = bool(np.allclose(out_f32, gold_f32, rtol=rtol, atol=atol, equal_nan=False))
    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] total_elements={output.size}, "
        f"max_abs_err={max_abs:.6e}, max_rel_err={max_rel:.6e} "
        f"(rtol={rtol}, atol={atol})"
    )
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify add_custom float16 output against golden.")
    parser.add_argument("--output", required=True, help="Path to NPU output binary (output_z.bin)")
    parser.add_argument("--golden", required=True, help="Path to golden binary (golden.bin)")
    parser.add_argument("--rtol", type=float, default=1e-3, help="Relative tolerance (default: 1e-3)")
    parser.add_argument("--atol", type=float, default=1e-3, help="Absolute tolerance (default: 1e-3)")
    args = parser.parse_args()

    ok = verify_result(args.output, args.golden, args.rtol, args.atol)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
