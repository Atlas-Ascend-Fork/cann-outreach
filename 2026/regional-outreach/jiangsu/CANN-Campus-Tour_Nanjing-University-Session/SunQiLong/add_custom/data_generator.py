#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
data_generator.py — 生成 add_custom 算子的输入数据与 golden 结果
形状: 二维 [N2, N1] = [4, 64]，float16，ND 格式
生成: x.bin / y.bin / golden.bin
优先使用 numpy；无 numpy 时退回标准库 struct + random。
"""
import struct
import random

N2, N1 = 4, 64
total = N2 * N1

try:
    import numpy as np
    x = np.random.uniform(-10, 10, size=(N2, N1)).astype(np.float16)
    y = np.random.uniform(-10, 10, size=(N2, N1)).astype(np.float16)
    golden = (x + y).astype(np.float16)
    x.tofile("x.bin")
    y.tofile("y.bin")
    golden.tofile("golden.bin")
    print(f"shape=[{N2},{N1}] dtype=float16 (numpy), golden[:5]={golden.flatten()[:5]}")
except ImportError:
    random.seed(42)

    def f32_to_f16_bits(f):
        """IEEE754 float32 -> float16 位级转换（舍入到最近，简化实现）"""
        x = struct.unpack('<I', struct.pack('<f', f))[0]
        sign = (x >> 16) & 0x8000
        exp = ((x >> 23) & 0xFF) - 127 + 15
        frac = x & 0x7FFFFF
        if exp <= 0:
            return sign                      # 下溢置零
        if exp >= 31:
            return sign | 0x7C00             # 上溢置 inf
        return sign | (exp << 10) | (frac >> 13)

    def write_half(path, values):
        with open(path, 'wb') as fp:
            fp.write(struct.pack('<%dH' % len(values), *values))

    xs = [random.uniform(-10, 10) for _ in range(total)]
    ys = [random.uniform(-10, 10) for _ in range(total)]
    # 用 float16 往返量化保证 golden 与硬件半精度加法一致
    def q16(f):
        return struct.unpack('<e', struct.pack('<e', f))[0]

    xs16 = [f32_to_f16_bits(v) for v in xs]
    ys16 = [f32_to_f16_bits(v) for v in ys]
    gs = [f32_to_f16_bits(q16(xs[i]) + q16(ys[i])) for i in range(total)]

    write_half("x.bin", xs16)
    write_half("y.bin", ys16)
    write_half("golden.bin", gs)
    print(f"shape=[{N2},{N1}] dtype=float16 (stdlib), golden[:5]={[round(v,4) for v in gs[:5]]}")

print("generated x.bin / y.bin / golden.bin")
