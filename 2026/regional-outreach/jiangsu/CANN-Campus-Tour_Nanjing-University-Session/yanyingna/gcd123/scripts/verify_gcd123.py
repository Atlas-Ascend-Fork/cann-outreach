#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gcd123 算子验证脚本
功能：使用 numpy/math 对 GCD（最大公约数）计算参考结果，与算子输出进行比对。
用法：
    python3 verify_gcd123.py --output-file <算子输出文件(.npy或.bin)> \
        --self-shape 4 1 6 1 --other-shape 1 3 6 8 \
        [--dtype float16]
说明：
    - 本脚本独立于算子运行环境，可作为 host 侧参考实现校验；
    - 若未提供 --output-file，则仅生成参考数据并打印期望结果，供测试脚本比对。
"""

import argparse
import math
import sys

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="gcd123 operator verification")
    parser.add_argument("--output-file", type=str, default=None,
                        help="算子输出数据文件（.npy 或原始 .bin）")
    parser.add_argument("--self-shape", type=int, nargs=4,
                        default=[4, 1, 6, 1], help="输入 self 的 4 维 shape")
    parser.add_argument("--other-shape", type=int, nargs=4,
                        default=[1, 3, 6, 8], help="输入 other 的 4 维 shape")
    parser.add_argument("--dtype", type=str, default="float16",
                        choices=["float16"], help="数据类型，当前仅支持 float16")
    parser.add_argument("--seed", type=int, default=42, help="随机数种子")
    return parser.parse_args()


def broadcast_shape(a, b):
    if len(a) != 4 or len(b) != 4:
        raise ValueError("gcd123 输入必须为 4 维 shape")
    out = []
    for da, db in zip(a, b):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError("shape (%s) 与 (%s) 不满足 Broadcast 关系" % (a, b))
    return tuple(out)


def gen_inputs(self_shape, other_shape, seed):
    rng = np.random.default_rng(seed)
    # 生成 [1, 256] 范围内的整数，转成 float16 精确表示，保证 GCD 结果为整数
    self_data = rng.integers(1, 256, size=self_shape).astype(np.float16)
    other_data = rng.integers(1, 256, size=other_shape).astype(np.float16)
    return self_data, other_data


def reference_gcd(self_data, other_data):
    out_shape = broadcast_shape(self_data.shape, other_data.shape)
    self_b = np.broadcast_to(self_data, out_shape)
    other_b = np.broadcast_to(other_data, out_shape)
    vec_gcd = np.vectorize(lambda x, y: math.gcd(int(x), int(y)))
    return vec_gcd(self_b, other_b).astype(np.float16)


def load_output(path, out_shape):
    dtype = np.float16
    if path.endswith(".npy"):
        data = np.load(path)
    else:
        data = np.fromfile(path, dtype=dtype)
    if data.size != int(np.prod(out_shape)):
        raise ValueError("输出数据元素数 %d 与期望 %d 不一致" % (data.size, np.prod(out_shape)))
    return data.reshape(out_shape)


def main():
    args = parse_args()
    self_data, other_data = gen_inputs(args.self_shape, args.other_shape, args.seed)
    try:
        expect = reference_gcd(self_data, other_data)
    except ValueError as exc:
        print("[ERROR] %s" % exc)
        return 1

    print("self shape : %s" % (self_data.shape,))
    print("other shape: %s" % (other_data.shape,))
    print("out shape  : %s" % (expect.shape,))

    if not args.output_file:
        print("未指定 --output-file，仅输出参考结果（前 10 个元素）：")
        print(expect.reshape(-1)[:10])
        np.save("gcd123_expect.npy", expect)
        self_data.tofile("gcd123_self.bin")
        other_data.tofile("gcd123_other.bin")
        print("已生成参考文件: gcd123_expect.npy / gcd123_self.bin / gcd123_other.bin")
        return 0

    actual = load_output(args.output_file, expect.shape)
    diff = np.abs(actual.astype(np.float32) - expect.astype(np.float32))
    max_diff = float(diff.max())
    if max_diff == 0.0:
        print("[PASS] gcd123 输出与参考结果完全一致")
        return 0
    print("[FAIL] 最大误差 %.6f，不一致元素数 %d / %d"
          % (max_diff, int((diff > 0).sum()), diff.size))
    return 1


if __name__ == "__main__":
    sys.exit(main())
