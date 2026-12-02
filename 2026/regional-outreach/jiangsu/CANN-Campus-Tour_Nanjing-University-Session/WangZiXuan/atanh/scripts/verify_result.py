#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 算子结果验证脚本。

将算子实际输出二进制文件与 golden 期望文件逐元素比对。
用法:
    python3 verify_result.py <golden_y.bin> <actual_y.bin> [rtol] [atol]
默认容差: rtol=1e-2, atol=1e-2（float16 精度）
退出码: 0 表示通过，1 表示失败。
"""
import sys
import numpy as np


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    golden_path = sys.argv[1]
    actual_path = sys.argv[2]
    rtol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-2
    atol = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-2

    golden = np.fromfile(golden_path, dtype=np.float16)
    actual = np.fromfile(actual_path, dtype=np.float16)

    if golden.size != actual.size:
        print("[FAIL] 元素个数不一致: golden=%d, actual=%d"
              % (golden.size, actual.size))
        sys.exit(1)

    g = golden.astype(np.float32)
    a = actual.astype(np.float32)
    diff = np.abs(g - a)
    ok = diff <= atol + rtol * np.abs(g)

    max_diff = float(diff.max()) if diff.size else 0.0
    bad = int(np.count_nonzero(~ok))

    print("[verify] 元素总数 = %d, 最大绝对误差 = %.6g, 超差元素 = %d"
          % (golden.size, max_diff, bad))
    if bad == 0:
        print("[verify] PASS")
        sys.exit(0)
    else:
        print("[verify] FAIL")
        sys.exit(1)


if __name__ == "__main__":
    main()
