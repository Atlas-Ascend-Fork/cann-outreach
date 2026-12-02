#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 算子离线精度验证脚本。

不依赖 NPU：用 numpy 计算 golden（按 float32 计算 atanh 后转为 float16），
与算子实际输出二进制文件逐元素比对。

用法：
    python3 verify_atanh.py --input input_x.bin --output output_y.bin --shape N4 N3 N2 N1

其中 input_x.bin / output_y.bin 分别为 float16 的输入数据与算子输出数据
（如通过 aclnn 调用样例或 PyTorch NPU 适配运行得到）。
"""
import argparse
import sys

import numpy as np

RTOL = 1e-3
ATOL = 1e-3


def main():
    parser = argparse.ArgumentParser(description="atanh operator offline verification")
    parser.add_argument("--input", required=True, help="path to input binary (float16)")
    parser.add_argument("--output", required=True, help="path to operator output binary (float16)")
    parser.add_argument("--shape", nargs=4, type=int, required=True,
                        help="tensor shape as N4 N3 N2 N1")
    args = parser.parse_args()

    n4, n3, n2, n1 = args.shape
    total = n4 * n3 * n2 * n1

    x = np.fromfile(args.input, dtype=np.float16)
    y = np.fromfile(args.output, dtype=np.float16)
    if x.size != total or y.size != total:
        print("[ERROR] data size mismatch: "
              f"expected {total}, got input {x.size}, output {y.size}")
        return 1

    x = x.reshape(n4, n3, n2, n1).astype(np.float32)
    y = y.reshape(n4, n3, n2, n1)

    # |x| >= 1 时 atanh 无定义，跳过这些点的 golden 计算
    valid = np.abs(x) < 1.0
    golden = np.arctanh(x) * valid  # 无效点置 0，不参与比对

    ok = np.isclose(y.astype(np.float32), golden, rtol=RTOL, atol=ATOL) | ~valid
    err = np.count_nonzero(~ok)
    ratio = err / y.size
    if ratio <= 1e-4:
        print("test pass!")
        return 0
    print(f"[ERROR] result error: {err}/{y.size} elements mismatch ({ratio:.6f})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
