# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""直调通路精度验证：比对 NPU 输出与 CPU Golden。

用法:
    python3 verify_result.py [output.bin] [golden.bin]
    默认路径：output/output.bin、output/golden.bin

精度判据（float16 算子常用的"双千分之一"口径）：
    |output - golden| <= ATOL + RTOL * |golden|
其中 ATOL = RTOL = 1e-3。float16 只能表示约 3~4 位有效十进制数字，
因此容差按 fp16 的舍入级别给，不能套用 float32 的 1e-5 / 1e-8。
"""

import os
import sys

import numpy as np

DTYPE = np.float16
RTOL = 1e-3
ATOL = 1e-3

SHAPE_FILE = "output/shape.txt"


def read_shape():
    """读取 Host 落盘的 shape（[N2, N1]），并做 N2*N1 的一致性校验。"""
    if not os.path.exists(SHAPE_FILE):
        return None
    with open(SHAPE_FILE, "r", encoding="utf-8") as f:
        parts = f.read().replace("\x00", "").split()
    if len(parts) < 2:
        return None
    return int(parts[0]), int(parts[1])


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "output/output.bin"
    gold_path = sys.argv[2] if len(sys.argv) > 2 else "output/golden.bin"

    if not os.path.exists(out_path):
        print(f"[verify] FAILED: 找不到 {out_path}（kernel 未写出结果？）")
        return 1
    if not os.path.exists(gold_path):
        print(f"[verify] FAILED: 找不到 {gold_path}（请先运行 gen_data.py）")
        return 1

    output = np.fromfile(out_path, dtype=DTYPE)
    golden = np.fromfile(gold_path, dtype=DTYPE)

    if output.size != golden.size:
        print(f"[verify] FAILED: 元素个数不一致 output={output.size} golden={golden.size}")
        return 1

    shape = read_shape()
    if shape is not None:
        n2, n1 = shape
        if n2 * n1 != output.size:
            print(f"[verify] FAILED: shape [{n2}, {n1}] 与元素个数 {output.size} 不匹配")
            return 1
        output = output.reshape(n2, n1)
        golden = golden.reshape(n2, n1)

    # 升到 float32 再比较，避免比较过程本身引入 fp16 舍入
    out_f32 = output.astype(np.float32)
    gold_f32 = golden.astype(np.float32)
    diff = np.abs(out_f32 - gold_f32)
    tolerance = ATOL + RTOL * np.abs(gold_f32)
    bad_mask = diff > tolerance
    bad_count = int(bad_mask.sum())

    print(f"[verify] shape = {shape if shape is not None else (output.size,)}, dtype = float16")
    print(f"[verify] elements = {output.size}, mismatches = {bad_count}")
    print(f"[verify] max |diff| = {diff.max():.6e}, mean |diff| = {diff.mean():.6e}, "
          f"max tolerance = {tolerance.max():.6e}")

    if bad_count == 0:
        print("[verify] PASSED")
        return 0

    # 打印前几个超差点，便于定位（行号/列号 -> 方便追到具体 tile）
    flat_bad = np.flatnonzero(bad_mask.reshape(-1))[:5]
    for idx in flat_bad:
        coord = np.unravel_index(idx, output.shape) if shape is not None else (idx,)
        print(f"[verify]   mismatch at {coord}: output={output.reshape(-1)[idx]!r} "
              f"golden={golden.reshape(-1)[idx]!r} diff={diff.reshape(-1)[idx]:.6e}")
    print("[verify] FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
