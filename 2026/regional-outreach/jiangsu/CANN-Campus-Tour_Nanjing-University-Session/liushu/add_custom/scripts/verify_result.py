# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""精度校验 - AddCustom 算子。

逐 Shape 比对 build/output/output_*.bin 与 golden，按 fp16 常用容差判定。
"""

import os
import sys

import numpy as np

DTYPE = np.float16
RTOL = 1e-3
ATOL = 1e-4

SHAPES = ["1_1_1_128", "1_4_32_64", "8_16_32_32"]


def verify_one(shape_name):
    out_path = os.path.join("output", f"output_{shape_name}.bin")
    golden_path = os.path.join("output", f"golden_{shape_name}.bin")

    if not os.path.exists(out_path):
        print(f"Shape {shape_name}: MISSING OUTPUT: {out_path}")
        return False
    if not os.path.exists(golden_path):
        print(f"Shape {shape_name}: MISSING GOLDEN: {golden_path}")
        return False

    out = np.fromfile(out_path, dtype=DTYPE)
    golden = np.fromfile(golden_path, dtype=DTYPE)

    if out.shape != golden.shape:
        print(f"Shape {shape_name}: SHAPE MISMATCH: output {out.shape} vs golden {golden.shape}")
        return False

    out32 = out.astype(np.float32)
    g32 = golden.astype(np.float32)

    # NaN 位置必须一致：NaN != NaN，所以单独判断
    nan_out, nan_gold = np.isnan(out32), np.isnan(g32)
    if not np.array_equal(nan_out, nan_gold):
        print(f"Shape {shape_name}: NaN pattern mismatch")
        return False

    valid = ~nan_gold
    if not np.any(valid):
        print(f"Shape {shape_name}: PASSED (all NaN)")
        return True

    diff = np.abs(out32[valid] - g32[valid])
    ok = np.all(diff <= ATOL + RTOL * np.abs(g32[valid]))

    if ok:
        print(f"Shape {shape_name}: PASSED (elements={out.size}, max diff={diff.max():.6f})")
        return True

    bad = diff > ATOL + RTOL * np.abs(g32[valid])
    print(f"Shape {shape_name}: FAILED (mismatch {int(bad.sum())}/{diff.size}, max diff={diff.max():.6f})")
    idx = np.where(valid)[0][bad][:5]
    for j in idx:
        print(f"    idx={j}: out={out32[j]:.6f}, golden={g32[j]:.6f}")
    return False


def main():
    print(f"\n{'=' * 52}")
    print("AddCustom 精度校验（rtol=1e-3, atol=1e-4）")
    print(f"{'=' * 52}")

    results = [(name, verify_one(name)) for name in SHAPES]
    passed = sum(1 for _, ok in results if ok)

    print(f"{'=' * 52}")
    print(f"Total {len(results)}, Passed {passed}, Failed {len(results) - passed}")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
