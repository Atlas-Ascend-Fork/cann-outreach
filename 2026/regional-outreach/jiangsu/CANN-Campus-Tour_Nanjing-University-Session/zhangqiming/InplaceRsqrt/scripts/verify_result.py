#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 InplaceRsqrt 算子输出（原位写回后的 self）与 golden 数据是否一致。

用法:
    python3 verify_result.py --golden ./data/golden.bin --output ./data/output.bin

说明:
    output.bin 是在 NPU 上执行算子后，将 self 张量 dump 出来的 float16 数据。
"""
import argparse

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="InplaceRsqrt result verifier")
    parser.add_argument("--golden", type=str, required=True,
                        help="期望结果文件 golden.bin (float16)")
    parser.add_argument("--output", type=str, required=True,
                        help="算子实际输出文件 output.bin (float16)")
    parser.add_argument("--rtol", type=float, default=1e-2,
                        help="相对误差容限，默认 1e-2")
    parser.add_argument("--atol", type=float, default=1e-3,
                        help="绝对误差容限，默认 1e-3")
    args = parser.parse_args()

    golden = np.fromfile(args.golden, dtype=np.float16)
    output = np.fromfile(args.output, dtype=np.float16)

    if golden.size != output.size:
        print("[FAIL] 元素个数不一致: golden=%d, output=%d"
              % (golden.size, output.size))
        raise SystemExit(1)

    gf = golden.astype(np.float32)
    of = output.astype(np.float32)

    # NaN 与 Inf 视为不一致
    if not np.all(np.isfinite(of)):
        print("[FAIL] 输出中存在 NaN/Inf")
        raise SystemExit(1)

    diff = np.abs(of - gf)
    threshold = args.atol + args.rtol * np.abs(gf)
    bad = np.where(diff > threshold)[0]

    if bad.size == 0:
        print("[PASS] output 与 golden 一致 (rtol=%g, atol=%g, %d elements)"
              % (args.rtol, args.atol, of.size))
    else:
        print("[FAIL] 有 %d/%d 个元素超差，首个超差下标 %d: "
              "golden=%.6f, output=%.6f" %
              (bad.size, of.size, bad[0], gf[bad[0]], of[bad[0]]))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
