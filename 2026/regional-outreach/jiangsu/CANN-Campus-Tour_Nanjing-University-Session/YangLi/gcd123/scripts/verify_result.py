#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Compare gcd123 device output with golden output.

The operator is integer-valued, so inside the exactly representable float16
range the outputs must match bit-exactly. The script also reports max abs diff
for diagnosis and exits non-zero on any mismatch.
"""

import argparse
import json
import os
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="verify gcd123 output")
    parser.add_argument("output", help="device output binary (float16)")
    parser.add_argument("golden", help="golden binary (float16)")
    parser.add_argument("--meta", default=None, help="meta.json path (default: alongside golden)")
    args = parser.parse_args()

    meta_path = args.meta
    if meta_path is None:
        meta_path = os.path.join(os.path.dirname(os.path.abspath(args.golden)), "meta.json")
    if not os.path.isfile(meta_path):
        print("[verify] ERROR: meta file not found: {}".format(meta_path))
        return 2

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    expected = int(meta["out_numel"])

    out = np.fromfile(args.output, dtype=np.float16)
    golden = np.fromfile(args.golden, dtype=np.float16)

    if out.size != expected or golden.size != expected:
        print("[verify] ERROR: size mismatch: output={}, golden={}, expected={}".format(
            out.size, golden.size, expected))
        return 2

    mismatch = np.flatnonzero(out != golden)
    if mismatch.size == 0:
        print("[verify] PASS: {} elements, exact match".format(expected))
        return 0

    max_abs = float(np.max(np.abs(out.astype(np.float32) - golden.astype(np.float32))))
    print("[verify] FAIL: {}/{} elements mismatch, max_abs_diff={:.6g}".format(
        mismatch.size, expected, max_abs))
    for idx in mismatch[:10]:
        print("  index={} out={} golden={}".format(int(idx), out[idx], golden[idx]))
    return 1


if __name__ == "__main__":
    sys.exit(main())
