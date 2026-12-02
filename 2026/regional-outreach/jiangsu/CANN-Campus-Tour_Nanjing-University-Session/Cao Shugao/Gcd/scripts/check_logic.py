#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用 Python 1:1 复刻 host 侧的 stride 计算 + kernel 侧的地址反解逻辑，
在随机 4 维 broadcast 形状上验证「按线性下标取数」与 numpy broadcast 完全等价。

被复刻的 C++ 逻辑（见 op_host/gcd123.cpp / op_kernel/gcd123.cpp）：
  host  : CalcBroadcastStride(inDim) -> stride[d] = (inDim[d] == 1) ? 0 : acc; acc *= inDim[d]
  kernel: CalcSrcOffset(outOffset, stride)
              left = outOffset
              for d = 3..0:
                  if outShape[d] > 1: coord = left % outShape[d]; left /= outShape[d]
                  else:              coord = 0
                  offset += coord * stride[d]
运行： python tools/check_logic.py
"""
import random
import sys

import numpy as np

from gcd123_ref import _gcd_int32, _to_int32, gcd123_ref

KDIM = 4


def pad_shape_to_4d(shape):
    """与 host 侧 PadShapeTo4d 一致：右对齐补 1。"""
    assert len(shape) <= KDIM
    return [1] * (KDIM - len(shape)) + [int(x) for x in shape]


def calc_broadcast_stride(in_dim):
    """与 host 侧 CalcBroadcastStride 一致。"""
    stride = [0] * KDIM
    acc = 1
    for d in range(KDIM - 1, -1, -1):
        stride[d] = 0 if in_dim[d] == 1 else acc
        acc *= in_dim[d]
    return stride


def calc_src_offset(out_offset, out_shape, stride):
    """与 kernel 侧 CalcSrcOffset 一致。"""
    offset = 0
    left = out_offset
    for d in range(KDIM - 1, -1, -1):
        if out_shape[d] > 1:
            coord = left % out_shape[d]
            left //= out_shape[d]
            offset += coord * stride[d]
    return offset


def simulate_kernel(self_np, other_np, block_length=None, block_num=None):
    """完全按 kernel 的循环方式（标量逐元素 + 线性下标反解）算出结果。"""
    out_shape = np.broadcast_shapes(self_np.shape, other_np.shape)
    self_dim = pad_shape_to_4d(self_np.shape)
    other_dim = pad_shape_to_4d(other_np.shape)
    out_dim = pad_shape_to_4d(out_shape)
    self_stride = calc_broadcast_stride(self_dim)
    other_stride = calc_broadcast_stride(other_dim)

    self_flat = self_np.reshape(-1)
    other_flat = other_np.reshape(-1)
    total = int(np.prod(out_dim))
    out_flat = np.zeros(total, dtype=np.float16)

    # host 侧切分：均分给 block_num 个 core
    if block_num is None:
        block_num = 4
    if block_length is None:
        block_length = -(-total // block_num)  # ceil
    # 与 host 侧 TilingFunc 一致：核数按 blockLength 反推，保证 [0, total) 全覆盖
    used = min(block_num, -(-total // block_length)) if block_length else 0
    covered = set()

    for core in range(used):
        start = core * block_length
        end = min(start + block_length, total)
        covered.update(range(start, end))
        for i in range(start, end):
            s_off = calc_src_offset(i, out_dim, self_stride)
            o_off = calc_src_offset(i, out_dim, other_stride)
            val = _gcd_int32(_to_int32(self_flat[s_off:s_off + 1])[0],
                             _to_int32(other_flat[o_off:o_off + 1])[0])
            out_flat[i] = np.float16(val)
    assert covered == set(range(total)), f"切分未覆盖全部输出元素: {len(covered)}/{total}"
    return out_flat.reshape(out_shape)


def random_case(rng):
    """随机构造一组满足 broadcast 关系的 4 维/低维形状。"""
    rank = rng.choice([4, 4, 4, 3, 2])
    base = [rng.choice([1, 2, 3, 4]) for _ in range(rank)]
    self_shape, other_shape = [], []
    for dim in base:
        # 每维按三种情况随机：完全相同 / self 广播 / other 广播
        mode = rng.choice(["same", "self_bc", "other_bc"])
        if mode == "same":
            s = o = dim
        elif mode == "self_bc":
            s, o = 1, dim
        else:
            s, o = dim, 1
        self_shape.append(s)
        other_shape.append(o)
    return tuple(self_shape), tuple(other_shape)


def make_data(shape, rng):
    """构造 float16 测试数据，包含 0、负数、非整数、NumPy 可表示的大整数。"""
    total = int(np.prod(shape)) if shape else 1
    values = []
    for _ in range(total):
        pick = rng.random()
        if pick < 0.1:
            v = 0.0
        elif pick < 0.25:
            v = -float(rng.randint(0, 64))
        elif pick < 0.5:
            v = float(rng.randint(0, 2048))          # float16 可精确表示
        elif pick < 0.7:
            v = rng.uniform(-100.0, 100.0)           # 小数，验证向零截断
        else:
            v = float(rng.choice([0.5, 1.5, 2.5, 3.9, -3.9, 0.0, 65504.0]))
        values.append(v)
    return np.array(values, dtype=np.float16).reshape(shape)


def main():
    rng = random.Random(20261122)
    np_rng = random.Random(7)
    fails = 0
    checked = 0

    fixed_cases = [
        ((4, 3, 2, 1), (1, 3, 1, 5)),
        ((1, 1, 1, 8), (2, 3, 4, 1)),
        ((2, 3, 4, 5), (2, 3, 4, 5)),
        ((1, 1, 1, 1), (1, 1, 1, 1)),
        ((5, 1, 7, 1), (5, 6, 7, 9)),
        ((3, 4), (1, 4)),
    ]
    cases = fixed_cases + [random_case(np_rng) for _ in range(60)]

    for self_shape, other_shape in cases:
        self_np = make_data(self_shape, rng)
        other_np = make_data(other_shape, rng)
        expect = gcd123_ref(self_np, other_np)
        got = simulate_kernel(self_np, other_np, block_num=4)
        checked += 1
        if expect.shape != got.shape or not np.array_equal(expect, got):
            fails += 1
            print(f"[FAIL] self{self_shape} other{other_shape}")
            print("  expect:\n", expect)
            print("  got:\n", got)
            if fails > 3:
                break
        # 换一种切分（每核 1 个元素、每核 7 个元素）再验一次
        total = int(np.prod(expect.shape))
        for block_len in (1, 7):
            cores = -(-total // block_len)  # 与 host 侧 usedCores 一致
            got2 = simulate_kernel(self_np, other_np, block_length=block_len, block_num=cores)
            checked += 1
            if expect.shape != got2.shape or not np.array_equal(expect, got2):
                fails += 1
                print(f"[FAIL] blockLength={block_len} self{self_shape} other{other_shape}")

    # 广播非法时应报错
    try:
        gcd123_ref(np.zeros((3, 4), np.float16), np.zeros((5, 4), np.float16))
        print("[FAIL] 非法 broadcast 未被检出")
        fails += 1
    except ValueError:
        print("[ OK ] 非法 broadcast 被正确拒绝")

    print(f"\n共校验 {checked} 组（含 3 种切分方式），失败 {fails} 组")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
