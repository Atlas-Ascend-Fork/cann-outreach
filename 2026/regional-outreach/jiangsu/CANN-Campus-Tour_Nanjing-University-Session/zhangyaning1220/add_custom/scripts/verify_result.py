#!/usr/bin/env python3
"""验证 add_custom 算子的输出结果。

用法:
    python3 verify_result.py <x.bin> <y.bin> <z_out.bin> [shape_n2] [shape_n1]

将算子实际输出 z_out 与期望值 z = x + y 逐元素比较，
输出最大绝对误差，误差小于阈值即判定通过。
"""

import sys

import numpy as np

RTOL = 1e-3
ATOL = 1e-3


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 1
    x_path, y_path, z_path = sys.argv[1], sys.argv[2], sys.argv[3]

    x = np.fromfile(x_path, dtype=np.float16)
    y = np.fromfile(y_path, dtype=np.float16)
    z = np.fromfile(z_path, dtype=np.float16)

    if not (x.size == y.size == z.size):
        print(f"[FAIL] 元素数不一致: x={x.size}, y={y.size}, z={z.size}")
        return 1

    z_gold = (x + y).astype(np.float16)
    max_err = float(np.max(np.abs(z.astype(np.float32) - z_gold.astype(np.float32))))

    if np.allclose(z.astype(np.float32), z_gold.astype(np.float32), rtol=RTOL, atol=ATOL):
        print(f"[PASS] 最大绝对误差 {max_err:.6g} 在容差范围内（rtol={RTOL}, atol={ATOL}）")
        return 0
    print(f"[FAIL] 最大绝对误差 {max_err:.6g} 超出容差（rtol={RTOL}, atol={ATOL}）")
    return 1


if __name__ == "__main__":
    sys.exit(main())
