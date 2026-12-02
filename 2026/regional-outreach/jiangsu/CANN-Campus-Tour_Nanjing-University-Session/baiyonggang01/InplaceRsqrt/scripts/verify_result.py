#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 InplaceRsqrt 算子输出: 逐元素比较 1/sqrt(x)，并确认原位覆盖。"""
import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="InplaceRsqrt result verifier")
    parser.add_argument("--shape", type=int, nargs=4, default=[4, 3, 2, 2],
                        help="4 维 Shape [N4, N3, N2, N1]")
    parser.add_argument("--input", type=str, default="input_self.bin",
                        help="算子执行前的输入数据文件")
    parser.add_argument("--output", type=str, default="output_self.bin",
                        help="算子原位覆盖后的输出数据文件")
    parser.add_argument("--rtol", type=float, default=1e-2, help="相对误差容忍度")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差容忍度")
    args = parser.parse_args()

    x = np.fromfile(args.input, dtype=np.float16)
    y = np.fromfile(args.output, dtype=np.float16)
    if x.size != y.size:
        print("FAIL: size mismatch, input %d, output %d" % (x.size, y.size))
        return 1
    x = x.reshape(args.shape).astype(np.float32)
    y = y.reshape(args.shape).astype(np.float32)

    golden = 1.0 / np.sqrt(x)
    ok = np.allclose(y, golden, rtol=args.rtol, atol=args.atol)
    if ok:
        print("PASS: max abs err = %.6g" % np.max(np.abs(y - golden)))
        return 0
    bad = np.argwhere(~np.isclose(y, golden, rtol=args.rtol, atol=args.atol))[:10]
    print("FAIL: mismatch at %s" % bad.tolist())
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
