#!/usr/bin/env python3
"""验证 atanh 算子的输出结果。

将设备侧输出的 y.bin 与 NumPy 计算的参考结果逐元素对比。

用法:
    python3 verify_result.py --input ./data/x.bin --output ./data/y.bin \
                             --shape 4 8 8 8
"""
import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Verify atanh op result")
    parser.add_argument("--input", type=str, required=True, help="input x.bin path")
    parser.add_argument("--output", type=str, required=True, help="device output y.bin path")
    parser.add_argument("--shape", type=int, nargs=4, default=[4, 8, 8, 8],
                        help="4-dim shape [N4, N3, N2, N1]")
    parser.add_argument("--rtol", type=float, default=1e-3, help="relative tolerance")
    parser.add_argument("--atol", type=float, default=1e-3, help="absolute tolerance")
    args = parser.parse_args()

    count = int(np.prod(args.shape))
    x = np.fromfile(args.input, dtype=np.float16, count=count)
    y = np.fromfile(args.output, dtype=np.float16, count=count)

    if x.size != count or y.size != count:
        print(f"FAIL: expected {count} elements, got x={x.size}, y={y.size}")
        return 1

    # 以 float32 精度计算参考值（float16 下 atanh 的数学定义）
    ref = np.arctanh(x.astype(np.float32))
    got = y.astype(np.float32)

    ok = np.allclose(got, ref, rtol=args.rtol, atol=args.atol)
    max_err = float(np.max(np.abs(got - ref))) if count > 0 else 0.0

    print(f"elements = {count}")
    print(f"max abs error = {max_err:.6g}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
