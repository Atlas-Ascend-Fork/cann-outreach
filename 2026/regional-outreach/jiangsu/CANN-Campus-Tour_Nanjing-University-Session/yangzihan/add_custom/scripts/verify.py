#!/usr/bin/env python3
"""add_custom 算子结果验证脚本。

读取算子输出 output_z.bin 与 gold 数据 golden_z.bin 比对，
按 float16 的容差要求判断逐元素相加结果是否正确。
用法: python3 scripts/verify.py [output_z.bin]
"""
import sys
import numpy as np

SHAPE = (8, 2048)
RTOL = 1e-3
ATOL = 1e-3


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "output_z.bin"
    golden = np.fromfile("golden_z.bin", dtype=np.float16)
    actual = np.fromfile(out_path, dtype=np.float16)

    if golden.shape != actual.shape:
        print(f"[FAIL] 元素数量不一致: golden={golden.size}, actual={actual.size}")
        sys.exit(1)

    ok = np.allclose(actual.astype(np.float32), golden.astype(np.float32),
                     rtol=RTOL, atol=ATOL)
    if ok:
        print("[PASS] output_z.bin 与 golden_z.bin 一致，add_custom 结果正确。")
    else:
        diff = np.abs(actual.astype(np.float32) - golden.astype(np.float32))
        print(f"[FAIL] 结果不一致，最大误差={diff.max()}, 不一致元素数={np.sum(diff > ATOL)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
