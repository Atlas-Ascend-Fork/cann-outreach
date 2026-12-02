# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""InplaceRsqrt 精度验证。

用法:
    python3 ../scripts/verify_result.py output/output.bin output/golden.bin [output/golden_fp32.bin]

判定标准（float16 单目向量算子）:
    最大相对误差 <= MAX_REL_TOL(4e-3)   且   平均相对误差 <= MEAN_REL_TOL(1e-3)

说明: vrsqrt 在 float16 上的硬件精度约为 2^-11(≈4.9e-4)，叠加 float16 本身的
表示误差（约 4.9e-4），因此以相对误差而非绝对误差作为判据。
"""

import sys

import numpy as np

DTYPE = np.float16
MAX_REL_TOL = 4e-3
MEAN_REL_TOL = 1e-3


def verify(output_path, golden_path, golden_fp32_path=None):
    output = np.fromfile(output_path, dtype=DTYPE)
    golden = np.fromfile(golden_path, dtype=DTYPE)

    if output.shape != golden.shape:
        print(f"[FAILED] 形状不一致: output {output.shape} vs golden {golden.shape}")
        return False

    if np.isnan(output).any() or np.isinf(output).any():
        print(f"[FAILED] 输出包含 NaN/Inf: nan={int(np.isnan(output).sum())}, "
              f"inf={int(np.isinf(output).sum())}")
        return False

    out32 = output.astype(np.float32)
    if golden_fp32_path is not None:
        ref32 = np.fromfile(golden_fp32_path, dtype=np.float32)
        if ref32.shape != out32.shape:
            print(f"[FAILED] 形状不一致: output {out32.shape} vs golden_fp32 {ref32.shape}")
            return False
    else:
        ref32 = golden.astype(np.float32)

    denom = np.maximum(np.abs(ref32), np.float32(1e-6))
    rel = np.abs(out32 - ref32) / denom
    max_rel = float(rel.max())
    mean_rel = float(rel.mean())
    bad = int((rel > MAX_REL_TOL).sum())

    print(f"[INFO] 元素数        : {output.size}")
    print(f"[INFO] 最大相对误差  : {max_rel:.3e} (阈值 {MAX_REL_TOL:.1e})")
    print(f"[INFO] 平均相对误差  : {mean_rel:.3e} (阈值 {MEAN_REL_TOL:.1e})")
    print(f"[INFO] 超阈值元素数  : {bad}")

    if max_rel <= MAX_REL_TOL and mean_rel <= MEAN_REL_TOL:
        print("[PASSED] 精度验证通过")
        return True

    idx = np.argsort(-rel)[:5]
    print("[FAILED] 精度验证不通过，误差最大的若干元素:")
    for i in idx:
        print(f"         idx={int(i)} output={out32[i]:.6f} golden={ref32[i]:.6f} rel={rel[i]:.3e}")
    return False


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python3 verify_result.py <output.bin> <golden.bin> [golden_fp32.bin]")
        sys.exit(1)
    g32 = sys.argv[3] if len(sys.argv) > 3 else None
    sys.exit(0 if verify(sys.argv[1], sys.argv[2], g32) else 1)
